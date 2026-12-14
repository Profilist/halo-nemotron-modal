"""Ablation arms for the writeup (Dec 13): single-switch "off" launches of the submitted commit ced0053d on 8x B200,
with head launches before and after each point's arms. NOT a scored result.

Each entry is one kit `python scripts/benchmarks/reference/compare.py measure <row> --point P --root R --out O` from the
root of a clean checkout (cloned from a git bundle, refused if dirty, if HEAD differs from the frozen sha, or if the
kit differs from base's), with the arm's HALO_* switches over the image's environment. Adapted from run2's harness
(/research/2026-12-08-run2/run2_modal.py: per-launch dirs on the volume, summary.jsonl, resume after finished launches,
cpu=64, port range) and the final run's protections (/research/2026-12-10-final/: fresh image, clean checkout, an
attempt budget a restart can't spend twice).

  ABL_TAG=<tag> ABL_CAP=<usd> modal deploy abl_modal.py     (through launch.py)

Outputs on halo-runs: /results/ablations/<tag>/<NN>_<kind>_<point>/ (launch.log, recording.json, measure.json,
run.log, env.json, fallback.json, expect.json), summary.jsonl (one line per launch as it finishes), budget.json,
exit.json, job.log.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
JOB = HERE / "job" if (HERE / "job" / "plan.py").exists() else Path("/job")
sys.path.insert(0, str(JOB))
import plan  # noqa: E402

TAG = os.environ.get("ABL_TAG", "abl")
CAP_USD = float(os.environ.get("ABL_CAP", "90"))
USD_PER_MIN = plan.RATE_PER_MIN
TIMEOUT_MIN = CAP_USD / USD_PER_MIN - 4  # function minutes the cap pays for, less a margin
BUDGET_MIN = TIMEOUT_MIN - 2  # shared by every attempt of the call (budget.json)
ROW = "nemotron-3.5-lightning-sft-ep8"
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
PORT_RANGE = "32768 60999"
OUT = f"/mnt/halo/results/ablations/{TAG}"
# The final run's root: ced0053d's own kit built this row's data there (measure checks it against its record).
ROOT = "/mnt/halo/final-root/ced0053d-pv1"
FALLBACK_SCAN = "/code/scripts/profiling/fallback_scan.py"

app = modal.App("halo-abl-ee6bb45b")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TOKENIZERS_PARALLELISM": "false",
    "ABL_TAG": TAG,
    "ABL_CAP": str(CAP_USD),
}
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(ENV)
    .add_local_dir(str(HERE / "bundle"), "/final")
    .add_local_dir(str(HERE / "job"), "/job", ignore=["__pycache__"])
)


def sh(cmd: str, log: Path, cwd: str = "/code", env: dict | None = None, deadline: float | None = None,
       commit: bool = True) -> int:
    """Run ``cmd`` with its output to ``log``; past ``deadline`` its process group is stopped (exit 124)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ (cd {cwd}) {cmd}", flush=True)
    f = open(log, "a", buffering=1)
    f.write(f"\n$ (cd {cwd}) {cmd}\n")
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})}, start_new_session=True)
    stopped = []

    def guard():
        while p.poll() is None:
            if deadline and time.time() > deadline:
                stopped.append(1)
                print("BUDGET SPENT: stopping the launch", flush=True)
                os.killpg(p.pid, signal.SIGTERM)
                for _ in range(120):
                    if p.poll() is not None:
                        return
                    time.sleep(1)
                os.killpg(p.pid, signal.SIGKILL)
                return
            time.sleep(5)

    threading.Thread(target=guard, daemon=True).start()
    for line in p.stdout:
        print(line, end="", flush=True)
        f.write(line)
    rc = p.wait()
    rc = 124 if stopped else rc
    f.write(f"[exit {rc}]\n")
    f.close()
    if commit:
        vol.commit()
    return rc


def checkout(log: Path) -> str:
    sha = Path("/final/SHA").read_text().strip()
    if not Path("/code/.git").exists():
        subprocess.run(f"git clone -q /final/final.bundle /code && git -C /code checkout -q --detach {sha}",
                       shell=True, check=True)
    subprocess.run("git config --global --add safe.directory '*'", shell=True, check=True)
    run = lambda c: subprocess.run(c, shell=True, cwd="/code", capture_output=True, text=True)  # noqa: E731
    head = run("git rev-parse HEAD").stdout.strip()
    dirty = run("git status --porcelain --ignored").stdout
    ancestor = run(f"git merge-base --is-ancestor {BASE} HEAD").returncode == 0
    kit = run(f"git diff --stat {BASE} HEAD -- scripts/benchmarks/reference/").stdout.strip()
    facts = {"sha": sha, "head": head, "dirty": dirty.splitlines()[:20], "base_is_ancestor": ancestor, "kit_diff": kit}
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(facts, indent=1) + "\n")
    print(json.dumps(facts, indent=1), flush=True)
    if head != sha or dirty or not ancestor or kit:
        raise SystemExit(f"checkout refused: {facts}")
    return sha


def ports() -> None:
    subprocess.run(f"sysctl -w net.ipv4.ip_local_port_range='{PORT_RANGE}'", shell=True)
    floor = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    if floor <= 20000:
        raise SystemExit(f"the ephemeral port range still starts at {floor}: the kit's port pool needs it above 20000")


def measure_cmd(point: str, out: str, root: str = ROOT) -> str:
    return f"python scripts/benchmarks/reference/compare.py measure {ROW} --point {point} --root {root} --out {out}"


def fallback(out: Path, entry_log: Path) -> dict:
    log = out / "launch.log"
    log = log if log.exists() else entry_log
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
            "summary_found": run.get("summary") is not None, "rows": run["kinds"]}


def expect(kind: str, out: Path) -> dict:
    arm = plan.ARMS.get(kind, {})
    if not arm.get("refuse") and not arm.get("expect"):
        return {}
    text = "\n".join(p.read_text(errors="replace") for p in out.rglob("*.log"))
    missing = [s for s in arm.get("expect", []) if s not in text]
    refused = [s for s in arm.get("refuse", []) if s in text]
    return {"missing": missing, "refused": refused, "ok": not missing and not refused}


def summary_line(entry: str, out: Path, rc, minutes: float, at: float, exp: dict, fb: dict, attempt: int) -> dict:
    import statistics

    line = {"entry": entry, "dir": out.name, "rc": rc, "minutes": round(minutes, 2), "at_min": round(at, 1),
            "try": attempt}
    rec = out / "recording.json"
    if rec.exists():
        r = json.loads(rec.read_text())
        t = r["step_times_s"][r["measured_from_step"] - 1:]
        line.update(tok_s_gpu=r.get("tokens_per_second_per_gpu"), step_ms=statistics.median(t) * 1000,
                    loss1=r["losses"][0], loss_mean=statistics.fmean(r["losses"][1:]),
                    ttfs_s=r.get("time_to_first_step_s"), peak_alloc=r.get("peak_mem_allocated_gib"),
                    peak_reserved=r.get("peak_mem_reserved_gib"), commit=r.get("halo_commit"),
                    data=r.get("data_verification", {}).get("result"))
    if exp:
        line["expect"] = exp
    line["fallback"] = {k: fb.get(k) for k in ("kinds", "unexpected_kinds", "summary_found", "error")}
    return line


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": vol}, timeout=1800)
def dry():
    """No GPU: the checkout checks, the image's environment, every arm's switch read by the tree as it reads it, the
    data at the root, the fallback scanner, and the exact measure command (which must stop at the GPU check)."""
    out = Path(f"{OUT}-dry")
    log = out / "job.log"
    sha = checkout(log)
    ports()
    sh("env | grep -E '^(CUDA_|NCCL_|PYTORCH_|HALO_|TORCH_|NVIDIA_|OMP_)' | sort", log)
    sh(f"python scripts/benchmarks/reference/compare.py show {ROW} | head -30", log)
    sh("python scripts/profiling/fallback_scan.py --help | head -3", log)
    entries = plan.entries()
    sh("echo " + " ".join(entries) + f" ; echo {len(entries)} entries", log)
    # Each arm's switches as the tree parses them (module constants read at import, or the per-call readers).
    probe = (
        "import json, os\n"
        "from halo.distributed.expert_parallel.deepep import settings as s\n"
        "import halo.distributed.fsdp as f\n"
        "import halo.models.checkpoint_graphs as g\n"
        "out = {'EP_CHECKPOINT_GRAPHS': s.EP_CHECKPOINT_GRAPHS, 'FORWARD_PREFETCH': f.FORWARD_PREFETCH,\n"
        "       'OPT_OVERLAP': f.OPT_OVERLAP, 'graph_tokens': g.graph_tokens(),\n"
        "       'unchecked_graph_tokens': g.unchecked_graph_tokens()}\n"
        "for name in dir(s):\n"
        "    if name.isupper() and any(k in name for k in ('SYNC_FREE_DISPATCH', 'QUACK', 'MXFP8_DISPATCH', 'FUSED_TOPK')):\n"
        "        out[name] = getattr(s, name)\n"
        "print('SWITCHES', json.dumps(out, default=str))\n"
    )
    Path("/tmp/probe.py").write_text(probe)
    for kind in ["head", *plan.ARMS]:
        env = plan.env_of(kind)
        prefix = " ".join(f"{k}={v}" for k, v in env.items())
        sh(f"echo '== {kind} {prefix}'; {prefix} PYTHONPATH=/code timeout 600 python /tmp/probe.py 2>&1 | tail -3", log)
    # The env names each arm sets, as they appear in the tree's code (a misspelt switch would read nowhere).
    names = sorted({k for arm in plan.ARMS.values() for k in arm["env"]})
    for name in names:
        sh(f"echo -n '{name}: '; grep -rl --include=*.py '\"{name}\"' halo | head -3 | tr '\\n' ' '; echo", log)
    # The data at the root for every point's length, as measure will check it.
    seqs = sorted({int(p.split("x")[0]) for p in plan.POINT_ORDER})
    sh("PYTHONPATH=/code python -c \"import sys; sys.path.insert(0, 'scripts/benchmarks/reference'); "
       "from pathlib import Path; import compare as c; row = c._require_row('" + ROW + "'); "
       f"print('DATA', c.require_data(Path('{ROOT}'), row, {seqs}))\"", log)
    rc = sh(measure_cmd("1024x1", "/tmp/dry-out", "/tmp/dry-root"), log)
    sh("git status --porcelain --ignored; echo status-rc=$?", log)
    (out / "exit.json").write_text(json.dumps({"sha": sha, "mode": "dry", "measure_rc": rc}) + "\n")
    vol.commit()
    return {"sha": sha, "measure_rc": rc, "entries": len(entries)}


@app.function(image=image, gpu="B200:8", cpu=64, memory=262144, volumes={"/mnt/halo": vol},
              timeout=int(TIMEOUT_MIN * 60))
def gpu(budget_min: float):
    start = time.time()
    out_root = Path(OUT)
    out_root.mkdir(parents=True, exist_ok=True)
    log = out_root / "job.log"
    budget_file = out_root / "budget.json"
    saved = json.loads(budget_file.read_text()) if budget_file.exists() else {}
    used_before, attempts = saved.get("used_min", 0.0), saved.get("attempts", 0) + 1
    left = budget_min - used_before

    def save_budget():
        budget_file.write_text(json.dumps({"used_min": round(used_before + (time.time() - start) / 60, 2),
                                           "attempts": attempts, "budget_min": budget_min,
                                           "left_min": round(left - (time.time() - start) / 60, 2)}))

    save_budget()
    vol.commit()
    with open(log, "a") as f:
        f.write(f"\n=== attempt {attempts} {time.strftime('%F %T')}: {used_before:.1f} min used before, "
                f"{left:.1f} min left\n")
    if left < 5:
        raise SystemExit(f"attempt {attempts}: the budget is spent ({used_before:.1f} of {budget_min:.1f} min)")
    stop = threading.Event()

    def beat():
        while not stop.wait(60):
            save_budget()
            vol.commit()

    threading.Thread(target=beat, daemon=True).start()
    sha = checkout(log)
    ports()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    sh("nvidia-smi -L; nproc; free -g | head -2", log)
    entries = plan.entries()
    need = plan.need_min(entries)
    (out_root / "entries.txt").write_text("\n".join(entries) + "\n")
    summary = out_root / "summary.jsonl"
    finished: set[str] = set()
    if summary.exists():
        for raw in summary.read_text().splitlines():
            line = json.loads(raw)
            if line.get("rc") == 0 and (out_root / line["dir"] / "recording.json").exists():
                finished.add(line["dir"].split("~")[0])
            if line.get("final"):
                finished.add(line["dir"].split("~")[0])  # a launch that failed twice: not run a third time
    deadline = start + left * 60
    rcs, stopped = {}, False
    for index, entry in enumerate(entries):
        kind, point = entry.split(":")
        name = f"{index:02d}_{kind}_{point}"
        if name in finished:
            rcs[name] = "finished by an earlier attempt"
            continue
        remaining = (deadline - time.time()) / 60
        if stopped or remaining < need[index]:
            stopped = True
            rcs[name] = f"skipped: {remaining:.1f} min left, needs {need[index]}"
            print(f"[{entry}] skipped, {remaining:.1f} min left", flush=True)
            continue
        env = plan.env_of(kind)
        for attempt in (1, 2):  # a crash is retried once
            out = out_root / (name if attempt == 1 else f"{name}~retry")
            out.mkdir(parents=True, exist_ok=True)
            cmd = measure_cmd(point, str(out))
            (out / "env.json").write_text(json.dumps({"entry": entry, "env": env, "cmd": cmd, "sha": sha}, indent=1))
            t0 = time.time()
            rc = sh(cmd, out / "run.log", env=env, deadline=deadline, commit=False)
            minutes = (time.time() - t0) / 60
            exp = expect(kind, out)
            if exp:
                (out / "expect.json").write_text(json.dumps(exp, indent=1))
            fb = fallback(out, out / "run.log")
            (out / "fallback.json").write_text(json.dumps(fb, indent=1))
            ok = rc == 0 and (out / "recording.json").exists()
            line = summary_line(entry, out, rc, minutes, (time.time() - start) / 60, exp, fb, attempt)
            if not ok and (attempt == 2 or rc == 124):
                line["final"] = True
            with open(summary, "a") as f:
                f.write(json.dumps(line) + "\n")
            rcs[out.name] = rc
            print(f"[{entry}] try {attempt} rc={rc} in {minutes:.1f} min at {(time.time() - start) / 60:.1f} min "
                  f"tok/s/GPU={line.get('tok_s_gpu')}", flush=True)
            vol.commit()
            if ok or rc == 124 or (deadline - time.time()) / 60 < need[index]:
                break
        (out_root / "exit_codes.json").write_text(json.dumps(rcs, indent=1))
        vol.commit()
    stop.set()
    save_budget()
    facts = {"sha": sha, "rcs": rcs, "attempt": attempts, "minutes": round((time.time() - start) / 60, 1)}
    (out_root / "exit.json").write_text(json.dumps(facts, indent=1) + "\n")
    vol.commit()
    return facts


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": vol}, timeout=1800)
def analyze():
    """CPU: the report's numbers (analyze.py) with the tree's own judging functions, over this job's summary and the
    base recordings of the final run and run2 (base losses don't depend on the host)."""
    log = Path(OUT) / "analyze.log"
    checkout(log)
    rc = sh(f"PYTHONPATH=/code python /job/analyze.py {OUT}", log)
    vol.commit()
    return rc
