"""Deploy halo-abl-ee6bb45b for a tag and cap, then spawn one call (it outlives this client).

  python launch.py dry <tag>
  python launch.py gpu <tag> <cap_usd>      # refuses while another app of ours has running tasks
  python launch.py analyze <tag>
Prints the call id last; calls.txt keeps a line per call.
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
cap = float(sys.argv[3]) if len(sys.argv) > 3 else 90.0
if mode == "gpu":
    apps = json.loads(subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True, check=True).stdout)
    busy = [a for a in apps if int(a.get("tasks") or 0) > 0 and "stopped" not in a.get("state", "")]
    for a in busy:
        print("RUNNING:", json.dumps(a))
    if busy and os.environ.get("ABL_FORCE") != "1":
        raise SystemExit("another app has running tasks: one 8-GPU job at a time (check them; ABL_FORCE=1 if CPU-only)")
env = {**os.environ, "ABL_TAG": tag, "ABL_CAP": str(cap)}
subprocess.run([MODAL, "deploy", str(HERE / "abl_modal.py")], env=env, check=True, cwd=HERE)
os.environ.update(ABL_TAG=tag, ABL_CAP=str(cap))
import modal  # noqa: E402

sys.path.insert(0, str(HERE))
import abl_modal  # noqa: E402

fn = modal.Function.from_name("halo-abl-ee6bb45b", mode)
call = fn.spawn(abl_modal.BUDGET_MIN) if mode == "gpu" else fn.spawn()
line = (f"{time.strftime('%F %T')} {mode} {tag} cap={cap:.0f} timeout={abl_modal.TIMEOUT_MIN:.0f}min "
        f"budget={abl_modal.BUDGET_MIN:.0f}min {call.object_id}")
with open(HERE / "calls.txt", "a") as f:
    f.write(line + "\n")
print(line)
print(call.object_id)
