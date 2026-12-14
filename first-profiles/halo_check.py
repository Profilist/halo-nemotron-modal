"""The 8-GPU check on Modal: the reference row, base commit vs our head, from a repo copy on the volume.

The repo (with .git) is uploaded to the volume at /repo first, so this runs from any machine with the Modal CLI:
  modal volume put --force halo-runs /path/to/halo-private /repo
  modal run --detach halo_check.py

Steps run in priority order, each writing under /mnt/halo/results/check/<tag>/ as it finishes:
  1. compare.py run at 8192x1: base vs head, warm-up plus 3 repeats per side, the kit's loss and batch checks
  2. peak memory and rate at 8192x6 (49,152 tokens, the row's token cap): one measure launch per tree
  3. compare.py run at 1024x1, if time is left
The function's timeout caps the spend (8x B200 at about $60/h).
"""

import os
import subprocess
import time
from pathlib import Path

import modal

ROW = "nemotron-3.5-lightning-sft-ep8"
BASE = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
TIMEOUT_MIN = 32  # 48 on the first launch; cut so the rerun stays inside the $50 Modal allowance
# Modal's gVisor containers start the ephemeral port range at 16000; the kit's port pool (tests/common/ports.py) needs
# the range above 20000 or every torchrun launch raises before it starts. Root in the container may move it.
PORT_RANGE = "32768 60999"
# Minutes that must be left to start steps 2 and 3.
STEP2_MIN = 9
STEP3_MIN = 16

app = modal.App("halo-nemotron-check")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/mnt/halo/repo",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_SCRATCH": "/mnt/halo",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


def sh(cmd: str, cwd: str, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n$ (cd {cwd}) {cmd}", flush=True)
    with open(log, "a") as f:
        f.write(f"\n$ (cd {cwd}) {cmd}\n")
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = p.wait()
        f.write(f"[exit {rc}]\n")
    vol.commit()
    return rc


@app.function(image=image, gpu="B200:8", volumes={"/mnt/halo": vol}, timeout=TIMEOUT_MIN * 60)
def check(tag: str = "c2aaa54e", steps: str = "1,2,3"):
    start = time.time()
    repo = "/mnt/halo/repo"
    out = Path(f"/mnt/halo/results/check/{tag}")
    log = out / "check.log"
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    sh("git config --global --add safe.directory '*'; git log --oneline -3; git status --short | head; nvidia-smi -L",
       repo, log)
    sh(f"sysctl -w net.ipv4.ip_local_port_range='{PORT_RANGE}'; cat /proc/sys/net/ipv4/ip_local_port_range", repo, log)
    floor = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    if floor <= 20000:
        msg = f"the ephemeral port range still starts at {floor}: stopping before any launch"
        print(msg, flush=True)
        (out / "exit_codes.txt").write_text(msg + "\n")
        vol.commit()
        return {"port_range": floor}
    rcs = {}
    left = lambda: TIMEOUT_MIN * 60 - (time.time() - start)  # noqa: E731
    if "1" in steps:
        rcs["run_8192x1"] = sh(
            f"python scripts/benchmarks/reference/compare.py run {ROW} --base {BASE} --points 8192x1 "
            f"--root /mnt/halo/ref --out {out}/run_8192x1", repo, log)
    if "2" in steps and left() > STEP2_MIN * 60:
        base_tree = "/mnt/halo/base-tree"
        if not Path(base_tree).exists():
            sh(f"git worktree add --detach {base_tree} {BASE}", repo, log)
        for name, tree in (("base", base_tree), ("head", repo)):
            rcs[f"measure_8192x6_{name}"] = sh(
                f"PYTHONPATH={tree} python scripts/benchmarks/reference/compare.py measure {ROW} --point 8192x6 "
                f"--root /mnt/halo/ref-{name} --out {out}/measure_8192x6_{name}", tree, log)
    if "3" in steps and left() > STEP3_MIN * 60:
        rcs["run_1024x1"] = sh(
            f"python scripts/benchmarks/reference/compare.py run {ROW} --base {BASE} --points 1024x1 "
            f"--root /mnt/halo/ref --out {out}/run_1024x1", repo, log)
    (out / "exit_codes.txt").write_text(repr(rcs) + f"\nminutes {(time.time() - start) / 60:.1f}\n")
    vol.commit()
    print(rcs, flush=True)
    return rcs
