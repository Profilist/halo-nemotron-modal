"""Deploy halo-final-b84 for a tag and cap, then spawn one call (it outlives this client).

  python launch.py dry <tag>
  python launch.py gpu <tag> <cap_usd>      # refuses while another app of ours has running tasks
Prints the call id; calls.txt keeps a line per call.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODAL = "/home/blob/venv/bin/modal"
mode, tag = sys.argv[1], sys.argv[2]
cap = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
if mode == "gpu":
    apps = json.loads(subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True, check=True).stdout)
    busy = [a for a in apps if int(a.get("Tasks") or a.get("tasks") or 0) > 0 and "stopped" not in json.dumps(a).lower()]
    for a in busy:
        print("RUNNING:", json.dumps(a))
    # CPU-only apps of the other sessions (halo-tests-*, *-cpu, freeze/prep checks) don't take GPUs.
    gpu_busy = [a for a in busy if not any(k in a.get("description", "") for k in ("tests", "cpu", "prep", "freeze"))]
    if gpu_busy and os.environ.get("FINAL_FORCE") != "1":
        raise SystemExit("another app has running tasks: one 8-GPU job at a time (check them; FINAL_FORCE=1 if CPU-only)")
env = {**os.environ, "FINAL_TAG": tag, "FINAL_CAP": str(cap)}
subprocess.run([MODAL, "deploy", str(HERE / "final_modal.py")], env=env, check=True, cwd=HERE)
os.environ.update(FINAL_TAG=tag, FINAL_CAP=str(cap))
import modal  # noqa: E402

sys.path.insert(0, str(HERE))
import final_modal  # noqa: E402

fn = modal.Function.from_name("halo-final-b84", mode)
call = fn.spawn(final_modal.BUDGET_MIN) if mode == "gpu" else fn.spawn()
line = f"{time.strftime('%F %T')} {mode} {tag} cap={cap:.0f} timeout={final_modal.TIMEOUT_MIN:.0f}min budget={final_modal.BUDGET_MIN:.0f}min {call.object_id}"
with open(HERE / "calls.txt", "a") as f:
    f.write(line + "\n")
print(line)
print(call.object_id)
