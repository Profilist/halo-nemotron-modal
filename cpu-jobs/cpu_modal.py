"""End-stage prep (session 22c19c): CPU tests in Halo's Blackwell image, CPU only, NO GPU.

Usage: ES_REPO=<checkout> ES_TAG=<tag> [ES_CPUS=16] modal run --detach scripts/cpu_modal.py --cmd "<cmd>"
The checkout is mounted at /code; the halo-runs volume at /mnt/halo. A spawned call writes its output to
/mnt/halo/research/2026-12-10-endstage/ci/<tag>.out whatever happens to the client.
"""
import os
import subprocess

import modal

REPO = os.environ.get("ES_REPO", "/workspace/endstage-22c19c/trees/prep")
CPUS = int(os.environ.get("ES_CPUS", "16"))
TAG = os.environ.get("ES_TAG", "x")
JOB = "/workspace/endstage-22c19c/scripts/job"
app = modal.App(f"halo-endstage-22c19c-{TAG}")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {"PYTHONPATH": "/code", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"}
ignore = [".git", "**/__pycache__", "*.log", ".ruff_cache"]
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(ENV)
    .add_local_dir(REPO, "/code", ignore=ignore)
    .add_local_dir(JOB, "/job")
)
OUT = "/mnt/halo/research/2026-12-10-endstage/ci"


@app.function(image=image, cpu=CPUS, memory=65536, volumes={"/mnt/halo": vol}, timeout=60 * 60)
def cpu(cmd: str, tag: str):
    subprocess.run("sysctl -w net.ipv4.ip_local_port_range='32768 60999' >/dev/null 2>&1 || true", shell=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{tag}.running", "w") as f:
        f.write(cmd + "\n")
    vol.commit()
    r = subprocess.run(["bash", "-c", cmd], cwd="/code", env={**os.environ, "PYTHONPATH": "/code"},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"{OUT}/{tag}.out", "w") as f:
        f.write(r.stdout[-80000:] + f"\nrc {r.returncode}\n")
    try:
        os.remove(f"{OUT}/{tag}.running")
    except OSError:
        pass
    vol.commit()
    return r.returncode


@app.local_entrypoint()
def main(cmd: str):
    print("spawned", cpu.spawn(cmd, TAG).object_id)
