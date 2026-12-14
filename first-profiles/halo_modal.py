"""Halo Competition experiments on Modal: our checkout (not the image's Halo) on Halo's 1.3.0 Blackwell image.

  modal run halo_modal.py::fetch           cache Lightning's weights and the reference data on the volume (CPU)
  modal run halo_modal.py::bench           one Mamba block on one B200 (mamba_layer_bench.py)
  modal run halo_modal.py::profile         the base on 8x B200: per-block shares and reference-row step times
"""

import os
import subprocess
from pathlib import Path

import modal

HALO = Path("/Users/larris/Projects/halo-private")
HERE = Path(__file__).resolve().parent.parent
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
ROW = "nemotron-3.5-lightning-sft-ep8"

app = modal.App("halo-nemotron")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {
    "PYTHONPATH": "/code",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_SCRATCH": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
}
base = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([]).env(ENV)
image = (
    base.add_local_dir(HALO, "/code", ignore=[".git", "**/__pycache__", "*.log"])
    .add_local_dir(HERE / "bench", "/bench")
)


def sh(cmd: str, log: str) -> int:
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {cmd}", flush=True)
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, shell=True, cwd="/code", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = p.wait()
    vol.commit()
    return rc


@app.function(image=image, volumes={"/mnt/halo": vol}, cpu=8, memory=32768, timeout=3 * 3600)
def fetch():
    from huggingface_hub import snapshot_download

    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    path = snapshot_download(MODEL, revision=REVISION, max_workers=16)
    print("weights at", path, flush=True)
    vol.commit()
    rc = sh(f"python scripts/benchmarks/reference/compare.py data {ROW} --root /mnt/halo/ref "
            "--seq 1024 --seq 8192", "/mnt/halo/logs/fetch_data.log")
    return rc


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": vol}, timeout=2 * 3600)
def bench(shapes: str = "1x1024,1x8192,6x8192,1x32768", arms: str = "halo,compiled,fla", tag: str = "b200"):
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    out = f"/mnt/halo/results/bench/{tag}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    return sh(f"nvidia-smi -L; python /bench/mamba_layer_bench.py --out {out} --shapes {shapes} --arms {arms}",
              f"/mnt/halo/logs/bench_{tag}.log")


hopper = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(ENV)
    .add_local_dir(HALO, "/code", ignore=[".git", "**/__pycache__", "*.log"])
    .add_local_dir(HERE / "bench", "/bench")
)
SWEEP_POINTS = "1x8192:100000,6x8192:50000,1x32768:50000"


def _ssd(what: str, tag: str, points: str, shapes: str, arms: str = "halo,triton,replay,fla") -> int:
    """The Triton SSD scan: its GPU test, the layer bench's halo/triton/fla arms, and the race sweep."""
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = f"/mnt/halo/triton-cache/{tag}"
    log = f"/mnt/halo/logs/ssd_{tag}.log"
    rc = sh("nvidia-smi -L", log)
    if "test" in what:
        for test in ("test_mamba2_scan.py", "test_gated_rms_norm.py"):
            rc |= sh(f"torchrun --nproc_per_node=1 tests/gpu/kernels/{test}", log)
    if "bench" in what:
        out = f"/mnt/halo/results/bench/{tag}.jsonl"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        rc |= sh(f"python /bench/mamba_layer_bench.py --out {out} --shapes {shapes} --arms {arms}", log)
    if "profile" in what:
        out = f"/mnt/halo/results/profile_ssd/{tag}.jsonl"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        rc |= sh(f"python /bench/ssd_profile.py --out {out} --shapes {shapes} --variants rows=64", log)
    if "sweep" in what:
        out = f"/mnt/halo/results/sweep/{tag}.jsonl"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        rc |= sh(f"python /bench/ssd_sweep.py --out {out} --points {points}", log)
    return rc


@app.function(image=image, cpu=8, memory=32768, timeout=3600)
def cpu_checks(tests: str = "tests/cpu/conventions"):
    """ruff and the CPU tests in the image (no GPU)."""
    rc = subprocess.run("ruff check halo tests && ruff format --check halo tests", shell=True, cwd="/code").returncode
    return rc | subprocess.run(f"pytest -m cpu -q -p no:cacheprovider {tests}", shell=True, cwd="/code").returncode


@app.function(image=image, cpu=2, memory=8192, timeout=1200)
def cpu_run(cmd: str):
    return subprocess.run(cmd, shell=True, cwd="/code").returncode


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": vol}, timeout=3600)
def ssd(what: str = "test", tag: str = "ssd_b200", points: str = SWEEP_POINTS,
        shapes: str = "1x1024,1x8192,6x8192,1x32768"):
    return _ssd(what, tag, points, shapes)


@app.function(image=hopper, gpu="H100", volumes={"/mnt/halo": vol}, timeout=3600)
def ssd_h100(what: str = "test", tag: str = "ssd_h100", points: str = SWEEP_POINTS,
             shapes: str = "1x1024,1x8192,6x8192,1x32768"):
    return _ssd(what, tag, points, shapes)


@app.function(image=image, gpu="B200:8", volumes={"/mnt/halo": vol}, timeout=3 * 3600)
def profile(points: str = "8192x1,1024x1,8192x6", tag: str = "b200"):
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    rcs = {}
    log = f"/mnt/halo/logs/profile_{tag}.log"
    snap = f"/mnt/halo/hf/hub/models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/snapshots/{REVISION}"
    os.environ["HALO_TEST_NEMOTRON_LIGHTNING_MODEL"] = snap
    for seq in (8192, 1024):
        rcs[f"blocks_{seq}"] = sh(
            f"torchrun --nproc_per_node=8 tests/gpu/models/test_nemotron_h_real_checkpoint.py --mode profile "
            f"--release lightning --seq {seq} --iters 5", log)
    for point in points.split(","):
        for n in (1, 2):  # measure makes no warm-up launch: read the second
            rcs[f"measure_{point}_{n}"] = sh(
                f"python scripts/benchmarks/reference/compare.py measure {ROW} --point {point} "
                f"--root /mnt/halo/ref --out /mnt/halo/results/profile/{tag}/{point}_{n}", log)
    print(rcs, flush=True)
    return rcs
