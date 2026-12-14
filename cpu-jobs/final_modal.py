"""The judged result: the kit's own `compare.py run` of the frozen submission commit against base, on 8x B200.

From a git bundle of the frozen branch (so the head is a clean checkout: modes, symlinks, no stray files), in a fresh
container of Halo's Blackwell image. Every launch's recording, log and the report go to the halo-runs volume as they
finish; a stopped job resumes from them (the kit reads back every launch the same base, head and kit finished).

  # 1. bundle the frozen commit (and its history back to base) and write its sha
  git -C <repo> bundle create /workspace/endstage-22c19c/final/final.bundle <branch>
  git -C <repo> rev-parse <branch> > /workspace/endstage-22c19c/final/SHA
  # 2. CPU dry run (no GPU): clone, clean tree, kit identical to base, row resolves
  FINAL_TAG=<tag> modal run --detach scripts/final_modal.py --mode dry
  # 3. the GPU run (Larris approves the spend first), and run.minutes from empty caches (its own container)
  FINAL_TAG=<tag> FINAL_CAP=<usd> modal run --detach scripts/final_modal.py --mode gpu
  FINAL_TAG=<tag> modal run --detach scripts/final_modal.py --mode cold

Outputs: /mnt/halo/results/final/<tag>/ (the kit's --out: <point>/{base,head}-{1..3}/, warm-up-*, max-batch/),
report.txt (`compare.py report`: the table and the manifest's result block), fallback_scan.jsonl and fallbacks.md (the
[halo-fallback] scan of every head launch), job.log, exit.json.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
FINAL = Path(os.environ.get("FINAL_DIR", "/workspace/endstage-22c19c/final"))
TAG = os.environ.get("FINAL_TAG", "final")
CAP_USD = float(os.environ.get("FINAL_CAP", "400"))
USD_PER_MIN = 1.083  # run2's bill: 8x B200 + 64 CPUs, per function minute
TIMEOUT_MIN = min(24 * 60 - 1, CAP_USD / USD_PER_MIN - 9)  # 9 min of cold start come out of the cap
ROW = "nemotron-3.5-lightning-sft-ep8"
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
PORT_RANGE = "32768 60999"
OUT = f"/mnt/halo/results/final/{TAG}"
ROOT = f"/mnt/halo/final-root/{TAG}"

app = modal.App(f"halo-final-22c19c-{TAG}")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# The model and dataset caches on the volume, as every measured job used; the image's own environment otherwise.
ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TOKENIZERS_PARALLELISM": "false",
    # The container imports this file again: the tag and cap travel in its environment.
    "FINAL_TAG": TAG,
    "FINAL_CAP": str(CAP_USD),
}
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(ENV)
    .add_local_dir(str(FINAL), "/final", ignore=["*.log", "results"])
)


def sh(cmd: str, log: Path, cwd: str = "/code", env: dict | None = None) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ (cd {cwd}) {cmd}", flush=True)
    with open(log, "a", buffering=1) as f:
        f.write(f"\n$ (cd {cwd}) {cmd}\n")
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, **(env or {})})
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = p.wait()
        f.write(f"[exit {rc}]\n")
    vol.commit()
    return rc


def checkout(log: Path) -> str:
    """Clone the bundle to /code at the frozen sha; raise unless the tree is clean and holds base as an ancestor."""
    sha = Path("/final/SHA").read_text().strip()
    if not Path("/code/.git").exists():
        subprocess.run(f"git clone -q /final/final.bundle /code && git -C /code checkout -q --detach {sha}",
                       shell=True, check=True)
    subprocess.run("git config --global --add safe.directory '*'", shell=True, check=True)
    head = subprocess.run("git rev-parse HEAD", shell=True, cwd="/code", capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run("git status --porcelain", shell=True, cwd="/code", capture_output=True, text=True).stdout
    ancestor = subprocess.run(f"git merge-base --is-ancestor {BASE} HEAD", shell=True, cwd="/code").returncode == 0
    kit = subprocess.run(f"git diff --stat {BASE} HEAD -- scripts/benchmarks/reference/", shell=True, cwd="/code",
                         capture_output=True, text=True).stdout.strip()
    facts = {"sha": sha, "head": head, "dirty": dirty.splitlines()[:20], "base_is_ancestor": ancestor, "kit_diff": kit}
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(facts, indent=1) + "\n")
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
    for log in sorted(out.glob("*/head-*/launch.log")) + sorted(out.glob("*/warm-up-head*/launch.log")):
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
    lines += [f"- UNEXPECTED {kind}: {len(logs)} launches ({', '.join(logs[:6])})" for kind, logs in unexpected.items()]
    lines += ["- no UNEXPECTED kind"] if not unexpected else []
    missing = [row["log"] for row in rows if not row.get("summary")]
    lines += [f"- launches without rank 0's train-end summary: {missing}"] if missing else []
    (out / "fallbacks.md").write_text("\n".join(lines) + "\n")
    return {"launches": len(rows), "unexpected": {k: len(v) for k, v in unexpected.items()}, "no_summary": missing}


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": vol}, timeout=1800)
def dry():
    """No GPU: the checkout checks, the image's environment, and the row as the kit resolves it."""
    out = Path(f"{OUT}-dry")
    log = out / "job.log"
    sha = checkout(log)
    ports()
    sh("env | grep -E '^(CUDA_|NCCL_|PYTORCH_|HALO_|TORCH_|NVIDIA_|OMP_)' | sort", log)
    sh(f"python scripts/benchmarks/reference/compare.py show {ROW}", log)
    sh("python scripts/benchmarks/reference/compare.py run --help | head -30", log)
    sh("python scripts/profiling/fallback_scan.py --help | head -5", log)
    sh("python -c 'import halo, halo.kernels.gpu_fallback as g; print(\"FALL_BACK\", g.FALL_BACK)'", log)
    (out / "exit.json").write_text(json.dumps({"sha": sha, "mode": "dry"}) + "\n")
    vol.commit()
    return sha


@app.function(image=image, gpu="B200:8", cpu=64, memory=262144, volumes={"/mnt/halo": vol},
              timeout=int(TIMEOUT_MIN * 60))
def gpu():
    start = time.time()
    out = Path(OUT)
    log = out.parent / f"{TAG}-job.log"
    sha = checkout(log)
    ports()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    sh("nvidia-smi -L; nproc; free -g | head -2", log)
    rc = sh(f"python scripts/benchmarks/reference/compare.py run {ROW} --base {BASE} --repeats 3 "
            f"--root {ROOT} --out {OUT}", log)
    report_rc = sh(f"python scripts/benchmarks/reference/compare.py report {OUT} > {out.parent}/{TAG}-report.txt 2>&1; "
                   f"cp {out.parent}/{TAG}-report.txt {OUT}/report.txt", log)
    scan = scan_fallbacks(out)
    exit_facts = {"sha": sha, "run_rc": rc, "report_rc": report_rc, "fallbacks": scan,
                  "minutes": round((time.time() - start) / 60, 1)}
    (out / "exit.json").write_text(json.dumps(exit_facts, indent=1) + "\n")
    vol.commit()
    return exit_facts


@app.function(image=image, gpu="B200:8", cpu=64, memory=262144, volumes={"/mnt/halo": vol}, timeout=45 * 60)
def cold():
    """run.minutes: run.command on the head from an empty scratch root and HF cache (model download and data build
    included), timed, in a fresh container; the measured run reads the volume's caches instead."""
    out = Path(f"{OUT}-cold")
    log = out / "job.log"
    sha = checkout(log)
    ports()
    env = {"HF_HOME": "/tmp/hf-cold", "HF_DATASETS_CACHE": "/tmp/hf-cold/datasets", "TMPDIR": "/tmp"}
    start = time.time()
    rc = sh(f"python scripts/benchmarks/reference/compare.py measure {ROW} --point 8192x1 --root /tmp/cold-root "
            f"--out {out}/measure_8192x1", log, env=env)
    facts = {"sha": sha, "rc": rc, "minutes": round((time.time() - start) / 60, 2)}
    (out / "exit.json").write_text(json.dumps(facts, indent=1) + "\n")
    vol.commit()
    return facts


@app.local_entrypoint()
def main(mode: str = "dry"):
    fn = {"dry": dry, "gpu": gpu, "cold": cold}[mode]
    if mode == "gpu":
        print(f"cap ${CAP_USD:.0f}: timeout {TIMEOUT_MIN:.0f} min")
    print("spawned", fn.spawn().object_id)
