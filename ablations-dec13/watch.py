"""python watch.py <call_id> <cap_usd> <tag>: wait on the GPU call; stop the app if today's billed cost of this
attempt's app passes the cap, or if the wall-clock estimate passes it by 10%. Exits when the call ends."""
import json
import subprocess
import sys
import time

import modal

MODAL = "/home/blob/venv/bin/modal"
APP = "halo-abl-ee6bb45b"
call_id, cap, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
start = time.time()
app_id = next(a["app_id"] for a in json.loads(subprocess.run([MODAL, "app", "list", "--json"], capture_output=True,
              text=True, check=True).stdout) if a["description"] == APP and "stopped" not in a["state"])
print(f"{time.strftime('%T')} watching {call_id} on {app_id}, cap ${cap}", flush=True)


def billed() -> float | None:
    try:
        out = subprocess.run([MODAL, "billing", "report", "--for", "today", "--resolution", "h", "--show-resources",
                              "--json"], capture_output=True, text=True, timeout=120).stdout
        return sum(float(r.get("cost", 0)) for r in json.loads(out) if r.get("object_id") == app_id)
    except Exception as error:  # noqa: BLE001
        print(f"billing read failed: {error}", flush=True)
        return None


# Billed for the app before this call (the dry runs): taken off.
before = billed() or 0.0
call = modal.FunctionCall.from_id(call_id)
last = 0.0
while True:
    try:
        result = call.get(timeout=0)
        print(f"{time.strftime('%T')} FINISHED {result}", flush=True)
        break
    except TimeoutError:
        pass
    except Exception as error:  # noqa: BLE001
        print(f"{time.strftime('%T')} ENDED {type(error).__name__}: {error}", flush=True)
        break
    minutes = (time.time() - start) / 60
    b = billed()
    if b is not None:
        last = b - before
    estimate = minutes * 1.082
    print(f"{time.strftime('%T')} {minutes:.1f} min, billed ${last:.2f} (this call), wall estimate ${estimate:.2f}",
          flush=True)
    if last > cap or estimate > cap * 1.1:
        print(f"PASSED THE CAP ${cap}: stopping {APP}", flush=True)
        subprocess.run([MODAL, "app", "stop", "--yes", APP])
        break
    time.sleep(120)
b = billed()
print(f"{time.strftime('%T')} final billed for this call: ${(b or 0) - before:.2f} (app total today ${b})", flush=True)
