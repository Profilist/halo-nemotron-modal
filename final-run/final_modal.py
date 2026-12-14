"""The final scored run (Dec 10 ruling): `competition/relaxed_repeats.py preview run` of the frozen commit against
base, 1 repeat per side, on 8x B200. Adapted from /research/2026-12-10-endstage/scripts/final_modal.py (bundle,
clean-checkout checks, port range) with the Dec 10 B200 check's protections (an attempt budget a restart can't spend
twice; cpu=64).

The script is the competition branch's copy, saved outside the checkout (/scratch in the container) and run from the
root of the clean checkout (/code), so the head state the kit records is the frozen commit's alone.

  # deploy, then spawn (the call outlives this client)
  FINAL_TAG=<tag> FINAL_CAP=<usd> modal deploy final_modal.py
  python -c 'import modal; print(modal.Function.from_name("halo-final-b84", "dry").spawn().object_id)'

Outputs on halo-runs: /results/final/<tag>/ (the kit's --out: <point>/{base,head}-1/, warm-up-*, max-batch/,
result.json, preview_stdout.log, report.txt, fallback_scan.jsonl, fallbacks.md, exit.json, budget.json), and the
job's log at /results/final/<tag>-job.log.
"""

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TAG = os.environ.get("FINAL_TAG", "final")
CAP_USD = float(os.environ.get("FINAL_CAP", "150"))
USD_PER_MIN = 1.09  # the B200 check's and run2's bill: 8x B200 + 64 CPUs, per function minute
COLD_START_MIN = 9
TIMEOUT_MIN = CAP_USD / USD_PER_MIN - COLD_START_MIN
BUDGET_MIN = TIMEOUT_MIN - 2  # shared by every attempt of the call (budget.json)
ROW = "nemotron-3.5-lightning-sft-ep8"
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
PORT_RANGE = "32768 60999"
OUT = f"/mnt/halo/results/final/{TAG}"
ROOT = f"/mnt/halo/final-root/{TAG}"
SCRIPT = "/scratch/relaxed_repeats.py"

app = modal.App("halo-final-b84")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TOKENIZERS_PARALLELISM": "false",
    "FINAL_TAG": TAG,
    "FINAL_CAP": str(CAP_USD),
}
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(ENV)
    .add_local_dir(str(HERE / "bundle"), "/final")
    .add_local_dir(str(HERE / "scratch"), "/scratch")
)


def sh(cmd: str, log: Path, cwd: str = "/code", env: dict | None = None, tee: Path | None = None,
       deadline: float | None = None) -> int:
    """Run ``cmd``, its output to ``log`` (and ``tee``); past ``deadline`` (time.time()) its process group is
    stopped (SIGTERM, then SIGKILL after 150 s) and the exit is 124."""
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ (cd {cwd}) {cmd}", flush=True)
    files = [open(log, "a", buffering=1)] + ([open(tee, "a", buffering=1)] if tee else [])
    for f in files:
        f.write(f"\n$ (cd {cwd}) {cmd}\n")
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})}, start_new_session=True)
    stopped = []

    def guard():
        while p.poll() is None:
            if deadline and time.time() > deadline:
                stopped.append(time.time())
                print("BUDGET SPENT: stopping the run", flush=True)
                os.killpg(p.pid, signal.SIGTERM)
                for _ in range(150):
                    if p.poll() is not None:
                        return
                    time.sleep(1)
                os.killpg(p.pid, signal.SIGKILL)
                return
            time.sleep(5)

    threading.Thread(target=guard, daemon=True).start()
    for line in p.stdout:
        print(line, end="", flush=True)
        for f in files:
            f.write(line)
    rc = p.wait()
    rc = 124 if stopped else rc
    for f in files:
        f.write(f"[exit {rc}]\n")
        f.close()
    vol.commit()
    return rc


def checkout(log: Path) -> str:
    """Clone the bundle to /code at the frozen sha; raise unless the tree is clean, holds base as an ancestor and its
    kit is identical to base's."""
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
    inside = Path("/code/competition/relaxed_repeats.py").exists()
    facts = {"sha": sha, "head": head, "dirty": dirty.splitlines()[:20], "base_is_ancestor": ancestor,
             "kit_diff": kit, "script_in_checkout": inside,
             "script_sha256": run(f"sha256sum {SCRIPT}").stdout.split()[0]}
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


def scan_fallbacks(out: Path) -> dict:
    """The [halo-fallback] table of every head launch (warm-ups included) by the head's own scanner."""
    rows, unexpected = [], {}
    logs = sorted(out.glob("*/head-*/launch.log")) + sorted(out.glob("*/warm-up-head*/launch.log"))
    for log in logs:
        p = subprocess.run(["python", "/code/scripts/profiling/fallback_scan.py", "--json", str(log)],
                           capture_output=True, text=True)
        try:
            run = json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            run = {"error": p.stderr[-500:]}
        run["log"] = str(log.relative_to(out))
        rows.append(run)
        for kind in run.get("kinds", []):
            if kind.get("verdict") == "UNEXPECTED":
                unexpected.setdefault(kind["kind"], []).append(run["log"])
    with open(out / "fallback_scan.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    lines = [f"# Fallback scan: {len(rows)} head launches", ""]
    lines += [f"- UNEXPECTED {kind}: {len(v)} launches ({', '.join(v[:6])})" for kind, v in unexpected.items()]
    lines += ["- no UNEXPECTED kind"] if not unexpected else []
    missing = [row["log"] for row in rows if not row.get("summary")]
    lines += [f"- launches without rank 0's train-end summary: {missing}"] if missing else []
    (out / "fallbacks.md").write_text("\n".join(lines) + "\n")
    return {"launches": len(rows), "unexpected": {k: len(v) for k, v in unexpected.items()}, "no_summary": missing}


def preview_cmd(out: str, root: str) -> str:
    return f"python {SCRIPT} preview run {ROW} --base {BASE} --root {root} --out {out}"


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": vol}, timeout=1800)
def dry():
    """No GPU: the checkout checks, the image's environment, the script's refusals and the row as the kit resolves
    it. The preview itself stops at require_gpus before any launch or data build."""
    out = Path(f"{OUT}-dry")
    log = out / "job.log"
    sha = checkout(log)
    ports()
    sh("env | grep -E '^(CUDA_|NCCL_|PYTORCH_|HALO_|TORCH_|NVIDIA_|OMP_)' | sort", log)
    sh(f"python scripts/benchmarks/reference/compare.py show {ROW}", log)
    sh(f"python {SCRIPT} preview run --help | head -40", log)
    sh("python -c 'import halo.kernels.gpu_fallback as g; print(\"FALL_BACK\", g.FALL_BACK)'", log)
    sh("python scripts/profiling/fallback_scan.py --help | head -5", log)
    # The exact command, which must stop at the GPU check (no GPU here) and not earlier, in a throwaway root/out.
    rc = sh(preview_cmd(f"/tmp/dry-out", "/tmp/dry-root"), log)
    sh("git status --porcelain --ignored; echo status-rc=$?", log)
    (out / "exit.json").write_text(json.dumps({"sha": sha, "mode": "dry", "preview_rc": rc}) + "\n")
    vol.commit()
    return {"sha": sha, "preview_rc": rc}


@app.function(image=image, gpu="B200:8", cpu=64, memory=262144, volumes={"/mnt/halo": vol},
              timeout=int(TIMEOUT_MIN * 60))
def gpu(budget_min: float):
    start = time.time()
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    log = out.parent / f"{TAG}-job.log"
    # The budget is shared by every attempt of this call: a container Modal restarts resumes after the launches an
    # earlier attempt finished (the kit reads them back from the same --out) with only the minutes left.
    budget_file = out.parent / f"{TAG}-budget.json"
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
        f.write(f"\n=== attempt {attempts}: {used_before:.1f} min used before, {left:.1f} min left\n")
    print(f"attempt {attempts}: {used_before:.1f} min used before, {left:.1f} min left", flush=True)
    if left < 10:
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
    stdout = out / "preview_stdout.log"
    with open(stdout, "a") as f:
        f.write(f"\n=== attempt {attempts} {time.strftime('%F %T')}\n")
    rc = sh(preview_cmd(OUT, ROOT), log, tee=stdout, deadline=start + left * 60)
    save_budget()
    report_rc = sh(f"python scripts/benchmarks/reference/compare.py report {OUT} > {OUT}/report.txt 2>&1", log)
    scan = scan_fallbacks(out)
    stop.set()
    save_budget()
    facts = {"sha": sha, "preview_rc": rc, "report_rc": report_rc, "fallbacks": scan, "attempt": attempts,
             "minutes": round((time.time() - start) / 60, 1)}
    (out / "exit.json").write_text(json.dumps(facts, indent=1) + "\n")
    vol.commit()
    return facts
