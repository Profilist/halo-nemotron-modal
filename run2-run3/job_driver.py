"""(run2: copied from /research/2026-12-06-next8, pair counts dropped.) Run scripts/training/sft.py for the next8 job's profiled launches, with two optional extras installed first:

- NEXT8_LABELS=1: the Dec 5 profile's record_function labels (prof_driver.install_labels). A label whose target moved
  since f5619c3b fails the install; the launch then runs unlabelled rather than not at all, and says so.
- NEXT8_COUNTS=<dir>: every rank's own per-expert routing counts, per MoE layer and step, as the bias-update callback
  reads them before its all-reduce (BalancingBiasCallback._count_step). Kept on the GPU and written once, at exit, to
  <dir>/counts_rank<r>_pid<p>.json (a process that counted nothing writes nothing), so the steps take no extra sync.
  Summed over ranks they are each expert's received rows. On a kit launch, whose launcher sets PYTHONPATH itself, the
  job installs usercustomize.py (below) in the container's user site instead, which hooks the same recorder in.
- NEXT8_ALLOC=<dir>: every rank's caching-allocator counters after each optimizer step (install_alloc), hooked in the
  same two ways.
- NEXT8_EXIT=1: timestamps from the script's "training completed" line to each rank's atexit, and rank 0's stacks every
  2 s meanwhile (install_exit_probe), for the exit gap.

  torchrun ... job_driver.py <config.yaml> [--key=value ...]
"""

import atexit
import json
import os
import runpy
import sys
import time
from pathlib import Path


def install_counts(out_dir: str) -> None:
    import torch

    from halo.callbacks import balancing

    cls = balancing.BalancingBiasCallback
    original = cls._count_step
    steps: list[tuple[int, torch.Tensor]] = []

    def count_step(self, global_step, per_layer):
        rows = [counts for counts in per_layer if counts is not None]
        if rows:
            steps.append((int(global_step), torch.stack([counts.detach().clone() for counts in rows])))
        return original(self, global_step, per_layer)

    cls._count_step = count_step

    def dump() -> None:
        if not steps:
            return
        rank = int(os.environ.get("RANK", "0"))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        data = {"rank": rank, "steps": [{"step": step, "counts": counts.cpu().tolist()} for step, counts in steps]}
        Path(out_dir, f"counts_rank{rank}_pid{os.getpid()}.json").write_text(json.dumps(data))

    atexit.register(dump)


def install_alloc(out_dir: str) -> None:
    """This rank's caching-allocator counters after every optimizer step (host-side reads, no sync), written at exit to
    <out_dir>/alloc_rank<r>_pid<p>.json; per-step deltas say whether the allocator keeps working past warm-up."""
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook

    keys = ("num_device_alloc", "num_device_free", "num_alloc_retries", "num_sync_all_streams", "num_ooms",
            "segment.all.current", "reserved_bytes.all.current", "reserved_bytes.all.peak")  # fmt: skip
    rows: list[dict] = []

    def record(optimizer, args, kwargs) -> None:
        stats = torch.cuda.memory_stats()
        rows.append({"time": time.time(), **{key: stats.get(key) for key in keys}})

    register_optimizer_step_post_hook(record)

    def dump() -> None:
        if not rows:
            return
        rank = int(os.environ.get("RANK", "0"))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        Path(out_dir, f"alloc_rank{rank}_pid{os.getpid()}.json").write_text(json.dumps({"rank": rank, "steps": rows}))

    atexit.register(dump)


def install_exit_probe() -> None:
    """When the training script logs that it completed: each rank's time, then rank 0's Python stacks every 2 s until
    the process exits, and each rank's time when its atexit handlers start (registered last, so they run first). The
    Dec 7 job's head ran 19-24 s from its last step to exit against the base's 9-14 s; this shows where that goes."""
    import faulthandler
    import logging

    rank = os.environ.get("RANK", "0")

    class _Watch(logging.Handler):
        fired = False

        def emit(self, record: logging.LogRecord) -> None:
            if self.fired or "training completed" not in record.getMessage():
                return
            self.fired = True
            print(f"[exit-probe] rank {rank} training completed at {time.time():.3f}", flush=True)
            if rank == "0":
                faulthandler.dump_traceback_later(2, repeat=True)
            atexit.register(lambda: print(f"[exit-probe] rank {rank} atexit starts at {time.time():.3f}", flush=True))

    logging.getLogger("halo.entrypoints.script").addHandler(_Watch(logging.INFO))


# Written to the user site for a kit launch: once halo.callbacks.balancing is imported, the recorder above patches it.
USERCUSTOMIZE = """
import os, sys
if os.environ.get("NEXT8_EXIT") and os.environ.get("RANK") is not None:
    sys.path.insert(0, "/job")
    import job_driver
    job_driver.install_exit_probe()
if os.environ.get("NEXT8_COUNTS") or os.environ.get("NEXT8_ALLOC"):
    import importlib.abc, importlib.util

    class _CountsHook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "halo.callbacks.balancing":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                sys.path.insert(0, "/job")
                import job_driver
                if os.environ.get("NEXT8_COUNTS"):
                    job_driver.install_counts(os.environ["NEXT8_COUNTS"])
                if os.environ.get("NEXT8_ALLOC"):
                    job_driver.install_alloc(os.environ["NEXT8_ALLOC"])

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _CountsHook())
"""


# The placement session's step-1 expert co-selection recorder (pairs/, from next8), on the entry the Modal script gives
# RECORD_PAIR_COUNTS (run2: the first head 8192x6 launch).
USERCUSTOMIZE += (Path(__file__).resolve().parent / "pairs" / "usercustomize_snippet.py").read_text()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if os.environ.get("NEXT8_LABELS") == "1":
        try:
            import prof_driver

            prof_driver.install_labels()
        except Exception as error:  # noqa: BLE001
            print(f"[job_driver] labels not installed, running unlabelled: {type(error).__name__}: {error}", flush=True)
    if os.environ.get("NEXT8_COUNTS"):
        install_counts(os.environ["NEXT8_COUNTS"])
    if os.environ.get("NEXT8_ALLOC"):
        install_alloc(os.environ["NEXT8_ALLOC"])
    if os.environ.get("NEXT8_EXIT"):
        install_exit_probe()
    sys.argv = ["scripts/training/sft.py", *sys.argv[1:]]
    runpy.run_path("scripts/training/sft.py", run_name="__main__")
