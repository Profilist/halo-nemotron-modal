"""(Dec 10 check: copied from /research/2026-12-08-run2/run2_modal.py; app name, output root, a budget shared across
attempts, and the 2-GPU test call are this copy's.)

run2: the one 8x B200 job that measures work's head (planned Dec 8; Larris approves the GPU launch).

Kit `measure` launches of the head (run2/head, origin/work), the base (db5cca3f), the head with knobs, the arm trees
(run2/*: work plus one unmerged branch each) and two profiled steps, in the order schedule.py gives. Recordings go to
results/run2/<tag>/<index>_<side>_<point>/ on halo-runs, committed after every launch, with a line per launch in
results/run2/<tag>/summary.jsonl, so a stop anywhere keeps what finished.

Launch through launch.py (deploy, then a spawned call that outlives its client: `modal run --detach` dies with its
launching client). The function's timeout is the cap's (cap / $1.083 - 9 min cold start), fixed when the app deploys;
the loop's budget goes in as an argument, as the container re-imports this file with its own defaults. Entries run in
order, and the first one with less time left than it needs (schedule.need_min: expected minutes + 10%) ends the run.

  python launch.py --tier A --tag a --cap 184          # prints the plan, deploys nothing
  python launch.py --tier A --tag a --cap 184 --go     # deploys and spawns run8
  python launch.py --dry --tag dry                     # deploys and spawns the CPU dry run (no GPU)
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Locally this folder; in the container Modal runs this file from /root and the folder is mounted at /job.
JOB = HERE if (HERE / "schedule.py").exists() else Path("/job")
sys.path.insert(0, str(JOB))
import schedule  # noqa: E402

APP_NAME = "halo-check-cc59b851"
OUT = "/mnt/halo/research/2026-12-10-check"
ROW = "nemotron-3.5-lightning-sft-ep8"
ROW_CONFIG = f"scripts/benchmarks/reference/configs/{ROW}.yaml"
PORT_RANGE = "32768 60999"
CAP_USD = float(os.environ.get("CAP_USD", "60"))
TIMEOUT_MIN = CAP_USD / schedule.GPU_RATE_PER_MIN - schedule.COLD_START_MIN[1]
# trees.json (build_trees.sh): tree name -> {"path": local worktree, "branch": run2/..., "commit": sha}.
TREES_FILE = JOB / "trees.json"
TREES = json.loads(TREES_FILE.read_text()) if TREES_FILE.exists() else {}

_SMI_BASE = "timestamp,index,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu"
SMI_FIELD_SETS = (
    _SMI_BASE + ",clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,"
    "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,"
    "clocks_event_reasons.hw_power_brake_slowdown",
    _SMI_BASE + ",clocks_throttle_reasons.active",
    _SMI_BASE,
)
HOST_FACTS = (
    "uname -r; lscpu | head -20; numactl -H || true; grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status; "
    "nvidia-smi -L; nvidia-smi topo -m || true; nvidia-smi -q -d CLOCK | head -30; nproc; free -g | head -2"
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_SCRATCH": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
    "QUACK_CACHE_DIR": "/mnt/halo/quack-cache",
}
ignore = [".git", "**/__pycache__", "*.log"]
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([]).env(ENV)
for _name, _tree in TREES.items():
    image = image.add_local_dir(_tree["path"], f"/{_name}", ignore=ignore)
image = image.add_local_dir(JOB, "/job", ignore=["*.out", "results", "__pycache__", "trees", "fetched"])


def sh(cmd: str, log: str, cwd: str, env: dict, commit: bool = True) -> int:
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
    if commit:
        vol.commit()
    return rc


def _ports() -> None:
    subprocess.run(f"sysctl -w net.ipv4.ip_local_port_range='{PORT_RANGE}'", shell=True)
    floor = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    if floor <= 20000:
        raise SystemExit(f"the ephemeral port range still starts at {floor}")


def _render(seq: int, batch: int, steps: int, out_dir: str) -> str:
    text = Path("/code", ROW_CONFIG).read_text()
    values = {"REF_SEQ": str(seq), "REF_BATCH": str(batch), "REF_STEPS": str(steps),
              "REF_DATA": f"/mnt/halo/ref/data/{ROW}/s{seq}/halo", "REF_OUTPUT_DIR": out_dir}
    for key, value in values.items():
        text = text.replace("${" + key + "}", value)
    return text


def _usercustomize(install: bool) -> None:
    import site

    sys.path.insert(0, "/job")
    import job_driver

    path = Path(site.getusersitepackages(), "usercustomize.py")
    if install:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(job_driver.USERCUSTOMIZE)
    else:
        path.unlink(missing_ok=True)


def _command(kind: str, point: str, out: str, index: int, write: bool = True) -> tuple[str, str, dict, str]:
    """The command, its working tree, its environment and its log for one entry."""
    if kind == "probe":
        tree, cmd = schedule.PROBES[point]
        return cmd, f"/{tree}", {"PYTHONPATH": f"/{tree}"}, f"{out}/probe.log"
    if kind == "prof":
        seq, batch = (int(x) for x in point.split("x"))
        work = f"/tmp/run-{index}"
        if write:
            os.makedirs(work, exist_ok=True)
            Path(f"{work}/config.yaml").write_text(_render(seq, batch, 8, f"{work}/output"))
        env = {"PYTHONPATH": "/code", "NEXT8_LABELS": "1", "NEXT8_EXIT": "1"}
        # One profiled step (step 7) on every rank.
        cmd = (f"torchrun --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29511 /job/job_driver.py "
               f"{work}/config.yaml --enable_torch_profiler=true --profiler_wait=5 --profiler_warmup=1 "
               f"--profiler_active=1 --profiler_ranks=all --profiler_output_dir={out}")
        return cmd, "/code", env, f"{out}/train.log"
    side = schedule.SIDES[kind]
    tree = f"/{side['tree']}"
    data = "/mnt/halo/ref-base" if kind == "base" else "/mnt/halo/ref"
    cmd = f"python scripts/benchmarks/reference/compare.py measure {ROW} --point {point} --root {data} --out {out}"
    env = {"PYTHONPATH": tree, **side["env"]}
    if side.get("nccl_debug"):
        # NCCL's own log, to per-process files beside the launch (not the kit's launch.log): init, environment and the
        # tuner, for the algorithm and protocol it chose.
        env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,ENV,TUNING", NCCL_DEBUG_FILE=f"{out}/nccl_debug.%h.%p.log")
    return cmd, tree, env, f"{out}/run.log"


def _expect(kind: str, out: str) -> dict:
    """The side's expected and refused log text, looked up in the launch's logs."""
    side = schedule.SIDES.get(kind, {})
    if not side.get("expect") and not side.get("refuse"):
        return {}
    text = "\n".join(p.read_text(errors="replace") for p in Path(out).rglob("*.log"))
    missing = [s for s in side.get("expect", []) if s not in text]
    refused = [s for s in side.get("refuse", []) if s in text]
    return {"missing": missing, "refused": refused, "ok": not missing and not refused}


FALLBACK_SCAN = "/code/scripts/profiling/fallback_scan.py"  # the head's (fallback/loud); imports no halo or torch


def _fallback(out: str, entry_log: str) -> dict:
    """The launch's [halo-fallback] table by the head's scanner, over the kit's launch.log (the ranks' output) or the
    entry's own log: each kind with its verdict, the UNEXPECTED ones, and whether rank 0's train-end summary was
    found. Trees older than fallback/loud (the base, fan) log no such lines, so they read as 0 kinds."""
    log = Path(out, "launch.log")
    log = log if log.exists() else Path(entry_log)
    if not log.exists():
        return {"error": f"no log at {log}"}
    try:
        p = subprocess.run([sys.executable, FALLBACK_SCAN, "--json", str(log)], capture_output=True, text=True, timeout=120)
        run = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}
    kinds = {row["kind"]: row["verdict"] for row in run["kinds"]}
    return {"log": log.name, "kinds": kinds, "unexpected": run["unexpected"],
            "unexpected_kinds": [k for k, v in kinds.items() if v == "UNEXPECTED"],
            "summary": run["summary"], "rows": run["kinds"]}


_NCCL_ALGO = re.compile(r"\b(NVLS(?:Tree)?|CollNet(?:Direct|Chain)?|PAT|Ring|Tree)\b")
_NCCL_INTEREST = re.compile(r"Algo|algorithm|NVLS|CTA|proto|Proto|Tuner|tuner|nvls|CollNet|PAT|ncclCommRegister|Register")


def _nccl_summary(out: str) -> dict:
    """NCCL's chosen algorithms from the per-process debug files of an arm that sets ``nccl_debug``: how often each
    algorithm name appears on the lines about algorithms, protocols, NVLS, CTAs, the tuner or registration, whether
    NVLS came up, and those lines (deduplicated, without NCCL's host:pid prefix) for reading."""
    files = sorted(Path(out).glob("nccl_debug.*.log"))
    counts: dict[str, int] = {}
    seen: dict[str, int] = {}
    lines = 0
    for f in files:
        for raw in f.read_text(errors="replace").splitlines():
            lines += 1
            if not _NCCL_INTEREST.search(raw):
                continue
            text = raw.split("NCCL INFO", 1)[-1].strip()
            seen[text] = seen.get(text, 0) + 1
            for algo in _NCCL_ALGO.findall(text):
                counts[algo] = counts.get(algo, 0) + 1
    return {"files": len(files), "lines": lines, "algorithms": counts,
            "nvls": any("NVLS" in k for k in seen), "lines_of_interest": sorted(seen, key=seen.get, reverse=True)[:80]}


def _summary_line(entry: str, out: str, rc, minutes: float, at: float, expect: dict, fallback: dict | None = None) -> dict:
    line = {"entry": entry, "dir": Path(out).name, "rc": rc, "minutes": round(minutes, 2), "at_min": round(at, 1)}
    rec = Path(out, "recording.json")
    if rec.exists():
        run = json.loads(rec.read_text())
        import statistics
        window = run["step_times_s"][run.get("measured_from_step", 1) - 1:]
        line.update(median_step_ms=round(statistics.median(window) * 1e3, 2) if window else None,
                    tok_s_gpu=run.get("tokens_per_second_per_gpu"), loss1=run["losses"][0],
                    loss_mean=sum(run["losses"][1:]) / max(len(run["losses"]) - 1, 1),
                    ttfs_s=run.get("time_to_first_step_s"), peak_reserved=run.get("peak_mem_reserved_gib"))
    if expect:
        line["expect"] = expect
    if fallback is not None:
        line["fallback"] = {k: fallback.get(k) for k in ("kinds", "unexpected", "error")}
        line["fallback"]["summary_found"] = fallback.get("summary") is not None
        if fallback.get("unexpected"):
            line["flag"] = f"UNEXPECTED fallback: {', '.join(fallback['unexpected_kinds'])}"
    return line


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": vol}, timeout=1800)
def cpu(cmd: str, tree: str = "/code", tag: str = "cpu"):
    """CPU in the image: the loss comparisons and log scan after the job."""
    _ports()
    return sh(cmd, f"{OUT}/logs/{tag}.log", tree, {"PYTHONPATH": tree})


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": vol}, timeout=3600)
def dry(runs: str, tag: str = "dry", tests: str = "{}"):
    """The CPU dry run: every tree, side, knob, entry, label and hook the GPU job will use, and each arm tree's CPU
    tests, written to results/run2/<tag>/dry.log. Exits non-zero (and says why) on any problem."""
    _ports()  # gloo tests need the port range above 20,000 too
    sys.path.insert(0, "/job")
    import dry_checks

    return dry_checks.main(runs.split(","), f"{OUT}/{tag}", json.loads(tests), sh, _command, TREES,
                           fallback_fn=_fallback, summary_fn=_summary_line)


@app.function(image=image, gpu="B200:8", cpu=64, memory=262144, volumes={"/mnt/halo": vol},
              timeout=int(TIMEOUT_MIN * 60))
def run8(runs: str, tag: str, budget_min: float):
    start = time.time()
    entries = runs.split(",")
    need = schedule.need_min(entries)
    # The expert co-selection recorder rides the first head launch at 8192x6.
    pairs_at = next((i for i, entry in enumerate(entries) if entry == "head:8192x6"), None)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    _ports()
    root = f"{OUT}/{tag}"
    os.makedirs(root, exist_ok=True)
    Path(f"{root}/runs.txt").write_text(runs + "\n")
    Path(f"{root}/trees.json").write_text(json.dumps(TREES, indent=1))
    sh(HOST_FACTS, f"{root}/host_facts.txt", "/code", {})
    smi_fields = next(
        (fields for fields in SMI_FIELD_SETS
         if subprocess.run(f"nvidia-smi --query-gpu={fields} --format=csv -i 0", shell=True, capture_output=True).returncode == 0),
        "timestamp,index,clocks.sm,power.draw",
    )  # fmt: skip
    print(f"nvidia-smi fields: {smi_fields}", flush=True)
    rcs = {}
    stopped = False
    # A restarted call (Modal reschedules an input whose container it lost, as run3 lost one after 106 minutes) resumes
    # after the launches an earlier attempt finished, rather than running them again into the same directories.
    finished: set[str] = set()
    if Path(f"{root}/summary.jsonl").exists():
        for raw in Path(f"{root}/summary.jsonl").read_text().splitlines():
            line = json.loads(raw)
            if line.get("rc") == 0 and Path(root, line["dir"], "recording.json").exists() or line["dir"].split("_")[1] in ("prof", "probe") and line.get("rc") == 0:
                finished.add(line["dir"])
        if finished:
            print(f"resuming: {len(finished)} launches finished by an earlier attempt", flush=True)
    # The loop budget is shared by every attempt of this call: an earlier attempt's minutes (budget.json, written after
    # each launch) come off this one's, so a restart can't spend the cap twice.
    budget_file = Path(f"{root}/budget.json")
    used_before = json.loads(budget_file.read_text()).get("used_min", 0.0) if budget_file.exists() else 0.0
    attempts = (json.loads(budget_file.read_text()).get("attempts", 0) if budget_file.exists() else 0) + 1
    budget_min = budget_min - used_before
    print(f"attempt {attempts}: {used_before:.1f} min used by earlier attempts, {budget_min:.1f} min left", flush=True)

    def _save_budget() -> None:
        budget_file.write_text(json.dumps({"used_min": round(used_before + (time.time() - start) / 60, 2),
                                           "attempts": attempts, "budget_left_min": round(budget_min - (time.time() - start) / 60, 2)}))
    _save_budget()
    vol.commit()
    for index, entry in enumerate(entries):
        kind, point = schedule.parse(entry)
        if f"{index}_{kind}_{point}" in finished:
            rcs[f"{index}:{entry}"] = "finished by an earlier attempt"
            continue
        left = budget_min - (time.time() - start) / 60
        # The first entry that no longer fits ends the run, so no later, shorter entry runs ahead of a skipped one.
        if stopped or left < need[index]:
            stopped = True
            rcs[f"{index}:{entry}"] = f"skipped: {left:.1f} min left"
            print(f"[{entry}] skipped, {left:.1f} min left", flush=True)
            continue
        out = f"{root}/{index}_{kind}_{point}"
        os.makedirs(out, exist_ok=True)
        cmd, cwd, env, entry_log = _command(kind, point, out, index)
        hooked = kind not in ("probe", "prof")
        if hooked:
            env["NEXT8_EXIT"] = "1"  # the exit-gap probe (job_driver), on every kit launch
        if index == pairs_at:
            env["RECORD_PAIR_COUNTS"] = f"{out}/pairs"  # step-1 expert co-selection counts (pairs/), no timed cost
            _usercustomize(True)
        Path(f"{out}/env.json").write_text(json.dumps({"tree": cwd, "env": env, "cmd": cmd}, indent=1))
        t0 = time.time()
        smi = subprocess.Popen(
            f"exec nvidia-smi --query-gpu={smi_fields} --format=csv -lms 200 > {out}/nvidia_smi.csv", shell=True
        )
        try:
            rcs[f"{index}:{entry}"] = sh(cmd, entry_log, cwd, env, commit=False)
        finally:
            smi.terminate()
            if hooked:
                _usercustomize(False)
        minutes = (time.time() - t0) / 60
        expect = _expect(kind, out)
        if expect:
            Path(f"{out}/expect.json").write_text(json.dumps(expect, indent=1))
        nccl = _nccl_summary(out) if schedule.SIDES.get(kind, {}).get("nccl_debug") else None
        if nccl is not None:
            Path(f"{out}/nccl.json").write_text(json.dumps(nccl, indent=1))
        fallback = _fallback(out, entry_log)
        Path(f"{out}/fallback.json").write_text(json.dumps(fallback, indent=1))
        line = _summary_line(entry, out, rcs[f"{index}:{entry}"], minutes, (time.time() - start) / 60, expect, fallback)
        if nccl is not None:
            line["nccl"] = {k: nccl.get(k) for k in ("files", "lines", "algorithms", "nvls")}
        if index == pairs_at:
            line["pairs"] = sorted(p.name for p in Path(out, "pairs").glob("*.pt")) if Path(out, "pairs").exists() else []
        if line.get("flag"):
            print(f"[{entry}] FLAG {line['flag']}", flush=True)
        with open(f"{root}/summary.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"[{entry}] rc={rcs[f'{index}:{entry}']} in {minutes:.1f} min (planned {need[index] / 1.1:.1f}), "
              f"at {(time.time() - start) / 60:.1f} min", flush=True)
        Path(f"{root}/exit_codes.txt").write_text(repr(rcs) + f"\nminutes {(time.time() - start) / 60:.1f}\n")
        _save_budget()
        vol.commit()
    Path(f"{root}/exit_codes.txt").write_text(repr(rcs) + f"\nminutes {(time.time() - start) / 60:.1f}\n")
    vol.commit()
    return rcs


GPU_TESTS = ("gated_rms_norm or mamba2_scan or mamba2_mixer or nemotron_mamba_mixer or row_sum or residual_rms_norm "
             "or graphed_moe_overlap or ep_overlap_schedule or ep_wire_width_combine or ep_buffer_backends "
             "or ep_mxfp8_dispatch")


@app.function(image=image, gpu="B200:2", cpu=16, memory=131072, volumes={"/mnt/halo": vol}, timeout=45 * 60)
def gputests(tag: str, tree: str = "code", tests: str = GPU_TESTS, gnorm: bool = True, name: str = "gputests"):
    """Item 1: the GPU tests the cleanup touches, on cleaned (/code), through the suite's own launcher (one torchrun
    per manifest row); then the gated-norm backward timed in both trees, with their outputs compared bit for bit."""
    _ports()
    root = f"{OUT}/{tag}/{name}"
    os.makedirs(root, exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    sh("nvidia-smi -L", f"{root}/host.log", f"/{tree}", {})
    rc = sh(f"python -m pytest tests/gpu/test_suite.py -k '{tests}' -v -rA --junitxml={root}/junit.xml "
            f"-p no:cacheprovider 2>&1", f"{root}/pytest.log", f"/{tree}", {"PYTHONPATH": f"/{tree}"})
    rcs = {"pytest": rc}
    if not gnorm:
        Path(f"{root}/exit_codes.json").write_text(json.dumps(rcs))
        vol.commit()
        return rcs
    for tree in ("code", "ref"):
        rcs[f"gnorm_{tree}"] = sh(f"python /job/gnorm_bench.py {root}/gnorm_{tree}.pt {tree}", f"{root}/gnorm.log",
                                  f"/{tree}", {"PYTHONPATH": f"/{tree}"})
    cmp = (
        "import torch; a=torch.load('{r}/gnorm_code.pt'); b=torch.load('{r}/gnorm_ref.pt'); "
        "print('[gnorm] bitwise', {{k: [bool(torch.equal(x, y)) for x, y in zip(a[k], b[k])] for k in a}})"
    ).format(r=root)
    rcs["gnorm_cmp"] = sh(f'python -c "{cmp}"', f"{root}/gnorm.log", "/code", {"PYTHONPATH": "/code"})
    Path(f"{root}/exit_codes.json").write_text(json.dumps(rcs))
    vol.commit()
    return rcs
