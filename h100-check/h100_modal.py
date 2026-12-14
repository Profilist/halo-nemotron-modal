"""Dec 10 H100 check (session 3a68f2e4 for b84ec6d4): the frozen head against the base on Modal 8x H100 80 GB.

Derived from /research/2026-12-10-check/harness/check_modal.py (itself run2_modal.py): kit `compare.py measure`
launches, one a side, interleaved base/head per point, recordings under /research/2026-12-10-h100/<tag>/ on halo-runs,
committed after every launch, with a line per launch in summary.jsonl. A restarted call resumes after the launches an
earlier attempt finished, and the loop budget is shared by every attempt (budget.json), so a restart can't spend the
cap twice.

Trees (trees.json): "head" = cleanup/merged at settings.env's HEAD_COMMIT, run with its HALO_* overrides (sides.json);
"base" = db5cca3f, plain.
"""

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
JOB = HERE if (HERE / "trees.json").exists() else Path("/job")

APP_NAME = "halo-h100-b84"
OUT = "/mnt/halo/research/2026-12-10-h100"
ROW = "nemotron-3.5-lightning-sft-ep8"
PORT_RANGE = "32768 60999"
TIMEOUT_MIN = 56  # $40 cap at ~$0.645 a minute (8 x $4.29/GPU-h + CPU and memory) less a few minutes of start
LAUNCH_TIMEOUT_S = 900
TREES = json.loads((JOB / "trees.json").read_text()) if (JOB / "trees.json").exists() else {}
SIDES = json.loads((JOB / "sides.json").read_text()) if (JOB / "sides.json").exists() else {}
# Expected minutes per launch before any is measured (H100 is ~2x B200's step time); later entries use the slowest
# measured launch of the same side.
DEFAULT_MIN = {"base": 5.0, "head": 4.0}
FIRST_EXTRA_MIN = 3.0

HOST_FACTS = (
    "nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; uname -r; "
    "lscpu | head -20; nproc; free -g | head -2; nvidia-smi topo -m || true; "
    "python -c 'import torch,triton;print(torch.__version__,triton.__version__,torch.cuda.get_device_capability())'"
)
SMI_FIELDS = "timestamp,index,name,memory.used,memory.total,clocks.sm,power.draw,temperature.gpu,utilization.gpu"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_SCRATCH": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
    "QUACK_CACHE_DIR": "/mnt/halo/quack-cache-h100",
}
ignore = [".git", "**/__pycache__", "*.log"]
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(ENV)
for _name, _tree in TREES.items():
    image = image.add_local_dir(_tree["path"], f"/{_name}", ignore=ignore)
image = image.add_local_dir(JOB, "/job", ignore=["*.out", "results", "__pycache__", "fetched"])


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


def _command(kind: str, point: str, out: str) -> tuple[str, str, dict, str]:
    side = SIDES[kind]
    tree = f"/{side['tree']}"
    data = "/mnt/halo/ref-base" if kind == "base" else "/mnt/halo/ref"
    cmd = (f"python scripts/benchmarks/reference/compare.py measure {ROW} --point {point} --root {data} --out {out} "
           f"--timeout {LAUNCH_TIMEOUT_S}")
    return cmd, tree, {"PYTHONPATH": tree, **side["env"]}, f"{out}/run.log"


FALLBACK_SCAN = "/head/scripts/profiling/fallback_scan.py"


def _fallback(out: str, entry_log: str) -> dict:
    log = Path(out, "launch.log")
    log = log if log.exists() else Path(entry_log)
    if not log.exists():
        return {"error": f"no log at {log}"}
    try:
        p = subprocess.run([sys.executable, FALLBACK_SCAN, "--json", str(log)], capture_output=True, text=True,
                           timeout=120)
        run = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}
    kinds = {row["kind"]: row["verdict"] for row in run["kinds"]}
    return {"log": log.name, "kinds": kinds, "unexpected": run["unexpected"],
            "unexpected_kinds": [k for k, v in kinds.items() if v == "UNEXPECTED"],
            "summary": run["summary"], "rows": run["kinds"]}


GREPS = {
    "oom": re.compile(r"OutOfMemory|out of memory|CUDA error: out of memory", re.I),
    "nonfinite": re.compile(r"\bnan\b|non-?finite|\binf\b loss|isfinite", re.I),
    "off_for_run": re.compile(r"They are off for this run"),
    "eager_or_refused": re.compile(r"eager|refus", re.I),
    "halo_warning": re.compile(r" - WARNING - |WARNING.*halo|halo.*WARNING"),
    "error": re.compile(r"Traceback|\bERROR\b|RuntimeError"),
}


def _greps(out: str) -> dict:
    """Counts and the first distinct lines of each pattern over every log of the launch (all ranks)."""
    result = {k: {"count": 0, "lines": []} for k in GREPS}
    for path in sorted(Path(out).rglob("*.log")):
        for raw in path.read_text(errors="replace").splitlines():
            for key, pattern in GREPS.items():
                if pattern.search(raw):
                    entry = result[key]
                    entry["count"] += 1
                    text = raw.strip()[:400]
                    if len(entry["lines"]) < 25 and text not in entry["lines"]:
                        entry["lines"].append(text)
    return result


def _smi_peak(path: str) -> dict:
    """The largest memory.used each GPU reached in the nvidia-smi samples (MiB), and the GPU name."""
    peaks: dict[str, int] = {}
    name = None
    try:
        for raw in Path(path).read_text().splitlines()[1:]:
            parts = [p.strip() for p in raw.split(",")]
            if len(parts) < 5:
                continue
            name = parts[2]
            used = int(parts[3].split()[0])
            peaks[parts[1]] = max(peaks.get(parts[1], 0), used)
    except Exception:  # noqa: BLE001
        pass
    return {"gpu": name, "max_used_mib": max(peaks.values()) if peaks else None, "per_gpu_mib": peaks}


def _summary_line(entry: str, out: str, rc, minutes: float, at: float, fallback: dict, greps: dict, smi: dict) -> dict:
    line = {"entry": entry, "dir": Path(out).name, "rc": rc, "minutes": round(minutes, 2), "at_min": round(at, 1)}
    rec = Path(out, "recording.json")
    if rec.exists():
        run = json.loads(rec.read_text())
        frm = run.get("measured_from_step", 1)
        window = run["step_times_s"][frm - 1:]
        line.update(
            measured_from_step=frm,
            median_step_ms=round(statistics.median(window) * 1e3, 2) if window else None,
            mean_step_ms=round(statistics.fmean(window) * 1e3, 2) if window else None,
            first_measured_step_ms=round(window[0] * 1e3, 2) if window else None,
            tok_s_gpu=run.get("tokens_per_second_per_gpu"), loss1=run["losses"][0],
            peak_allocated=run.get("peak_mem_allocated_gib"), peak_reserved=run.get("peak_mem_reserved_gib"),
            ttfs_s=run.get("time_to_first_step_s"),
        )
    for raw in reversed(Path(out, "run.log").read_text(errors="replace").splitlines() if Path(out, "run.log").exists()
                        else []):
        if raw.startswith("REFERENCE_RESULT"):
            line["has_reference_result"] = True
            break
    line["fallback"] = {k: fallback.get(k) for k in ("kinds", "unexpected", "error")}
    line["fallback"]["summary_found"] = fallback.get("summary") is not None
    line["greps"] = {k: v["count"] for k, v in greps.items()}
    line["smi"] = {k: smi[k] for k in ("gpu", "max_used_mib")}
    flags = []
    if fallback.get("unexpected"):
        flags.append(f"UNEXPECTED fallback: {', '.join(fallback['unexpected_kinds'])}")
    if greps["oom"]["count"]:
        flags.append("out-of-memory text in the logs")
    if rc != 0:
        flags.append(f"rc {rc}")
    if flags:
        line["flag"] = "; ".join(flags)
    return line


@app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": vol}, timeout=1200)
def dry(entries: str, tag: str = "dry"):
    """No GPU: each tree imports its kit, the row and its data roots resolve, the side env parses, and the scanner
    runs. Writes <tag>/dry.log."""
    _ports()
    root = f"{OUT}/{tag}"
    log = f"{root}/dry.log"
    rc = 0
    rc |= sh("ls /head /base /job; cat /job/sides.json /job/trees.json; ls /mnt/halo/ref/data/" + ROW +
             " /mnt/halo/ref-base/data/" + ROW, log, "/job", {}, commit=False)
    for tree in ("head", "base"):
        rc |= sh(f"python scripts/benchmarks/reference/compare.py show {ROW}", log, f"/{tree}",
                 {"PYTHONPATH": f"/{tree}"}, commit=False)
    for entry in entries.split(","):
        kind, point = entry.split(":")
        cmd, cwd, env, _ = _command(kind, point, f"{root}/x")
        sh(f"echo '[dry] {entry}: (cd {cwd}) {cmd} env={json.dumps(env)}'", log, cwd, {}, commit=False)
    rc |= sh(f"python {FALLBACK_SCAN} --json /job/h100_modal.py", log, "/head", {}, commit=False)
    rc |= sh("python -c 'import halo, torch; print(halo.__file__, torch.__version__)'", log, "/head",
             {"PYTHONPATH": "/head"}, commit=False)
    Path(f"{root}/dry_rc.txt").write_text(f"{rc}\n")
    vol.commit()
    return rc


@app.function(image=image, gpu="H100!:8", cpu=64, memory=262144, volumes={"/mnt/halo": vol},
              timeout=TIMEOUT_MIN * 60)
def run8(runs: str, tag: str, budget_min: float):
    start = time.time()
    entries = runs.split(",")
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    _ports()
    root = f"{OUT}/{tag}"
    os.makedirs(root, exist_ok=True)
    Path(f"{root}/runs.txt").write_text(runs + "\n")
    Path(f"{root}/trees.json").write_text(json.dumps(TREES, indent=1))
    Path(f"{root}/sides.json").write_text(json.dumps(SIDES, indent=1))
    sh(HOST_FACTS, f"{root}/host_facts.txt", "/head", {"PYTHONPATH": "/head"})
    names = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                           capture_output=True, text=True).stdout.strip().splitlines()
    print(f"GPUs: {names}", flush=True)
    if len(names) != 8 or not all("H100" in n and "80GB" in n.replace(" ", "") for n in names):
        Path(f"{root}/wrong_gpu.txt").write_text("\n".join(names) + "\n")
        vol.commit()
        raise SystemExit(f"not 8x H100 80GB: {names}")

    finished: set[str] = set()
    observed: dict[str, list[float]] = {}
    if Path(f"{root}/summary.jsonl").exists():
        for raw in Path(f"{root}/summary.jsonl").read_text().splitlines():
            line = json.loads(raw)
            observed.setdefault(line["entry"].split(":")[0], []).append(line["minutes"])
            if line.get("rc") == 0 and Path(root, line["dir"], "recording.json").exists():
                finished.add(line["dir"])
        print(f"resuming: {len(finished)} launches finished by an earlier attempt", flush=True)
    budget_file = Path(f"{root}/budget.json")
    prior = json.loads(budget_file.read_text()) if budget_file.exists() else {}
    used_before = prior.get("used_min", 0.0)
    attempts = prior.get("attempts", 0) + 1
    budget_min = budget_min - used_before
    print(f"attempt {attempts}: {used_before:.1f} min used before, {budget_min:.1f} min left", flush=True)

    def _save_budget() -> None:
        budget_file.write_text(json.dumps({"used_min": round(used_before + (time.time() - start) / 60, 2),
                                           "attempts": attempts,
                                           "budget_left_min": round(budget_min - (time.time() - start) / 60, 2)}))

    def _need(index: int) -> float:
        """Minutes this entry needs (with 10%), counting the head launch that pairs with a base one."""
        def one(kind: str) -> float:
            seen = observed.get(kind)
            m = max(seen) if seen else DEFAULT_MIN[kind] + (FIRST_EXTRA_MIN if not observed else 0.0)
            return m
        kind, point = entries[index].split(":")
        m = one(kind)
        if kind == "base" and index + 1 < len(entries) and entries[index + 1] == f"head:{point}":
            m += one("head")
        return m * 1.1

    _save_budget()
    vol.commit()
    rcs = {}
    stopped = False
    for index, entry in enumerate(entries):
        kind, point = entry.split(":")
        name = f"{index}_{kind}_{point}"
        if name in finished:
            rcs[f"{index}:{entry}"] = "finished by an earlier attempt"
            continue
        left = budget_min - (time.time() - start) / 60
        need = _need(index)
        if stopped or left < need:
            stopped = True
            rcs[f"{index}:{entry}"] = f"skipped: {left:.1f} min left, needs {need:.1f}"
            print(f"[{entry}] skipped, {left:.1f} min left, needs {need:.1f}", flush=True)
            continue
        out = f"{root}/{name}"
        os.makedirs(out, exist_ok=True)
        cmd, cwd, env, entry_log = _command(kind, point, out)
        Path(f"{out}/env.json").write_text(json.dumps({"tree": cwd, "env": env, "cmd": cmd}, indent=1))
        t0 = time.time()
        smi = subprocess.Popen(
            f"exec nvidia-smi --query-gpu={SMI_FIELDS} --format=csv -lms 250 > {out}/nvidia_smi.csv", shell=True)
        try:
            rcs[f"{index}:{entry}"] = sh(cmd, entry_log, cwd, env, commit=False)
        finally:
            smi.terminate()
        minutes = (time.time() - t0) / 60
        observed.setdefault(kind, []).append(minutes)
        fallback = _fallback(out, entry_log) if kind == "head" else {}
        Path(f"{out}/fallback.json").write_text(json.dumps(fallback, indent=1))
        greps = _greps(out)
        Path(f"{out}/greps.json").write_text(json.dumps(greps, indent=1))
        smi_peak = _smi_peak(f"{out}/nvidia_smi.csv")
        line = _summary_line(entry, out, rcs[f"{index}:{entry}"], minutes, (time.time() - start) / 60, fallback,
                             greps, smi_peak)
        if line.get("flag"):
            print(f"[{entry}] FLAG {line['flag']}", flush=True)
        with open(f"{root}/summary.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"[{entry}] rc={rcs[f'{index}:{entry}']} in {minutes:.1f} min (needed {need / 1.1:.1f}), "
              f"at {(time.time() - start) / 60:.1f} min: {json.dumps({k: line.get(k) for k in ('median_step_ms', 'peak_allocated', 'peak_reserved')})}",
              flush=True)
        Path(f"{root}/exit_codes.txt").write_text(repr(rcs) + f"\nminutes {(time.time() - start) / 60:.1f}\n")
        _save_budget()
        vol.commit()
    Path(f"{root}/exit_codes.txt").write_text(repr(rcs) + f"\nminutes {(time.time() - start) / 60:.1f}\n")
    Path(f"{root}/done.txt").write_text(time.strftime("%F %T") + "\n")
    _save_budget()
    vol.commit()
    return rcs
