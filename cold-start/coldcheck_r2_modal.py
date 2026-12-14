"""Cold-launch check (session f641, approved by Larris Dec 11): kit `measure` launches of base, before and after at
1024x1 and 8192x6, each arm x point in its own fresh 8x B200 container (max_inputs=1) with every compile cache pointed
at an empty per-launch directory, then a warm repeat in the same container; and the DeepEP precompile GPU test on 2
GPUs. One 8-GPU container at a time. The driver stops before the estimated bill would pass the cap.

  modal deploy coldcheck_modal.py && python -c "import modal; modal.Function.from_name('halo-coldcheck-f641',
      'driver').spawn(tag='r1')"
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "halo-coldcheck-f641-r2"
OUT = "/mnt/halo/research/2026-12-11-coldcheck"
ROW = "nemotron-3.5-lightning-sft-ep8"
RATE8 = 286.0 / 262.0  # $ per 8x B200 function minute, as billed on run2
RATE2 = RATE8 / 4 + 0.03
BOOT_MIN = 1.5  # a fresh GPU container's start, billed before the function body runs
HERE = Path(__file__).resolve().parent
TREES = {"after": "ced0053da4214fd1cd53f53670bfea64148ef22f"}  # cand/final with the precompile fix, from ./after2
ORDER = [("after", "1024x1"), ("after", "8192x6")]
# Expected function minutes per container (cold + warm launch + boot), for the budget check before each.
EXPECT_MIN = {"1024x1": 7.5, "8192x6": 8.5}
EXPECT_MIN_BASE = {"1024x1": 8.0, "8192x6": 12.0}
CACHE_VARS = ("TRITON_CACHE_DIR", "EP_JIT_CACHE_DIR", "QUACK_HOME", "QUACK_CACHE_DIR",
              "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUTE_DSL_CACHE_DIR", "TMPDIR")
HOME_CACHES = ("~/.triton", "~/.deep_ep", "~/.quack", "~/.cache", "~/.nv", "/tmp/torchinductor_root")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_SCRATCH": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
}
ignore = [".git", "**/__pycache__", "*.log"]
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([]).env(ENV)
for _name in TREES:
    image = image.add_local_dir(str(HERE / "after2"), f"/{_name}", ignore=ignore)


def sh(cmd: str, log: str, cwd: str, env: dict) -> int:
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    print(f"$ (cd {cwd}) {cmd}", flush=True)
    with open(log, "a", buffering=1) as f:
        f.write(f"\n$ (cd {cwd}) {cmd}\n")
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, **env})
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = p.wait()
        f.write(f"[exit {rc}]\n")
    return rc


def _ports() -> None:
    subprocess.run("sysctl -w net.ipv4.ip_local_port_range='32768 60999'", shell=True)


def _cache_listing(env: dict) -> dict:
    """Bytes and files under each cache variable's directory and the home caches."""
    out = {}
    for name, path in [*((v, env[v]) for v in CACHE_VARS), *((p, os.path.expanduser(p)) for p in HOME_CACHES)]:
        files = [f for f in Path(path).rglob("*") if f.is_file()] if os.path.isdir(path) else []
        out[name] = {"path": path, "files": len(files), "bytes": sum(f.stat().st_size for f in files)}
    return out


@app.function(image=image, gpu="B200:8", cpu=64, memory=262144, volumes={"/mnt/halo": vol}, timeout=17 * 60,
              max_inputs=1)
def cold8(arm: str, point: str, tag: str) -> dict:
    """One fresh container: a cold kit launch with empty caches, then a warm repeat over the caches it filled."""
    t0 = time.time()
    _ports()
    root = f"{OUT}/{tag}/{arm}_{point}"
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    cache = f"/mnt/halo/coldcache/{tag}/{arm}_{point}"
    shutil.rmtree(cache, ignore_errors=True)
    env = {"PYTHONPATH": f"/{arm}"}
    for var in CACHE_VARS:
        env[var] = f"{cache}/{var.lower()}"
        os.makedirs(env[var])
    # Container-local and short: multiprocessing binds AF_UNIX sockets under TMPDIR (108-byte path limit).
    env["TMPDIR"] = "/tmp/t"
    os.makedirs("/tmp/t", exist_ok=True)
    data = "/mnt/halo/ref-base" if arm == "base" else "/mnt/halo/ref"
    result = {"arm": arm, "point": point, "commit": TREES[arm], "env": env}
    for phase in ("cold", "warm"):
        out = f"{root}/{phase}"
        os.makedirs(out)
        result[f"{phase}_caches_before"] = _cache_listing(env)
        Path(f"{out}/caches_before.json").write_text(json.dumps(result[f"{phase}_caches_before"], indent=1))
        start = time.time()
        rc = sh(f"python scripts/benchmarks/reference/compare.py measure {ROW} --point {point} --root {data} "
                f"--out {out}", f"{out}/run.log", f"/{arm}", env)
        result[f"{phase}_rc"], result[f"{phase}_min"] = rc, round((time.time() - start) / 60, 2)
        if Path("/after/scripts/profiling/fallback_scan.py").exists() and Path(out, "launch.log").exists():
            p = subprocess.run(["python", "/after/scripts/profiling/fallback_scan.py", "--json", f"{out}/launch.log"],
                               capture_output=True, text=True, timeout=120)
            Path(f"{out}/fallback.json").write_text(p.stdout)
        vol.commit()
    result["caches_after"] = _cache_listing(env)
    result["function_min"] = round((time.time() - t0) / 60, 2)
    Path(f"{root}/result.json").write_text(json.dumps(result, indent=1))
    vol.commit()
    return result


@app.function(image=image, gpu="B200:2", cpu=16, memory=131072, volumes={"/mnt/halo": vol}, timeout=40 * 60,
              max_inputs=1)
def test2(tag: str) -> dict:
    """The DeepEP precompile GPU test from after, on 2 GPUs, through its own launcher."""
    t0 = time.time()
    _ports()
    root = f"{OUT}/{tag}/gputest"
    os.makedirs(root, exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    rc = sh("python tests/gpu/parallelism/ep/test_ep_deepep_precompile.py", f"{root}/test_ep_deepep_precompile.log",
            "/after", {"PYTHONPATH": "/after", "HALO_TEST_NPROC": "2", "TMPDIR": "/mnt/halo/tmp"})
    result = {"rc": rc, "function_min": round((time.time() - t0) / 60, 2)}
    Path(f"{root}/result.json").write_text(json.dumps(result))
    vol.commit()
    return result


@app.function(image=image, cpu=1, memory=2048, volumes={"/mnt/halo": vol}, timeout=150 * 60)
def driver(tag: str, cap_usd: float, run_test: bool = True) -> dict:
    """Spawns the 2-GPU test, then runs the 8-GPU containers one at a time while the estimated bill stays under the
    cap; writes spend.json after each."""
    root = f"{OUT}/{tag}"
    os.makedirs(root, exist_ok=True)
    spend = {"cap_usd": cap_usd, "containers": [], "usd_8gpu": 0.0, "skipped": []}
    test_call = test2.spawn(tag) if run_test else None
    test_reserve = 40 * RATE2 if run_test else 0.0  # the test's worst case, held back until it reports
    for arm, point in ORDER:
        expect = (EXPECT_MIN_BASE if arm == "base" else EXPECT_MIN)[point] * RATE8
        if spend["usd_8gpu"] + test_reserve + expect > cap_usd:
            spend["skipped"].append(f"{arm}_{point}")
            continue
        t = time.time()
        try:
            r = cold8.remote(arm, point, tag)
            status = {"cold_rc": r.get("cold_rc"), "warm_rc": r.get("warm_rc"), "function_min": r["function_min"]}
        except Exception as error:  # noqa: BLE001
            status = {"error": f"{type(error).__name__}: {error}"}
        wall = (time.time() - t) / 60
        billed = max(wall, status.get("function_min", 0) + BOOT_MIN)
        spend["usd_8gpu"] = round(spend["usd_8gpu"] + billed * RATE8, 2)
        spend["containers"].append({"arm": arm, "point": point, "wall_min": round(wall, 2), **status})
        try:
            if test_call is None:
                raise LookupError("no test")
            done = test_call.get(timeout=0)
            test_reserve = (done["function_min"] + BOOT_MIN) * RATE2
            spend["test"] = done
        except Exception:  # noqa: BLE001 (still running)
            pass
        spend["usd_est"] = round(spend["usd_8gpu"] + test_reserve, 2)
        Path(f"{root}/spend.json").write_text(json.dumps(spend, indent=1))
        vol.commit()
    if "test" not in spend and test_call is not None:
        try:
            spend["test"] = test_call.get(timeout=45 * 60)
            test_reserve = (spend["test"]["function_min"] + BOOT_MIN) * RATE2
        except Exception as error:  # noqa: BLE001
            spend["test"] = {"error": f"{type(error).__name__}: {error}"}
    spend["usd_est"] = round(spend["usd_8gpu"] + test_reserve, 2)
    Path(f"{root}/spend.json").write_text(json.dumps(spend, indent=1))
    vol.commit()
    return spend
