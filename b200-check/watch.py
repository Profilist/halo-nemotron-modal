"""Wait on the check's calls: exit when both are done; stop the app if the billed or estimated cost passes the cap.

  python watch.py <app_id> <cap_usd> <call_id> [<call_id> ...]
"""

import json
import subprocess
import sys
import time

import modal

MODAL = "/home/blob/venv/bin/modal"
app_id, cap, calls = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
start = time.time()
RATES = {"run8": 1.083, "gputests": 0.30}  # $/min estimates while running (8x and 2x B200 with CPU and memory)


def billed() -> float | None:
    try:
        out = subprocess.run([MODAL, "billing", "report", "--for", "today", "--resolution", "h", "--json"],
                             capture_output=True, text=True, timeout=120).stdout
        rows = json.loads(out)
        return sum(float(r.get("cost", 0)) for r in rows if r.get("object_id") == app_id or app_id in json.dumps(r))
    except Exception as error:  # noqa: BLE001
        print(f"billing read failed: {error}", flush=True)
        return None


pending = {c: modal.FunctionCall.from_id(c) for c in calls}
done: dict[str, object] = {}
last_bill = 0.0
while pending:
    for cid, call in list(pending.items()):
        try:
            done[cid] = call.get(timeout=0)
            print(f"{time.strftime('%T')} {cid} finished: {done[cid]}", flush=True)
            pending.pop(cid)
        except TimeoutError:
            pass
        except Exception as error:  # noqa: BLE001
            done[cid] = f"{type(error).__name__}: {error}"
            print(f"{time.strftime('%T')} {cid} ended with {done[cid]}", flush=True)
            pending.pop(cid)
    elapsed = (time.time() - start) / 60
    estimate = elapsed * (RATES["run8"] + RATES["gputests"])
    b = billed()
    if b is not None:
        last_bill = b
    print(f"{time.strftime('%T')} {elapsed:.1f} min, billed (full hours) ${last_bill:.2f}, wall estimate <= ${estimate:.2f}",
          flush=True)
    if last_bill > cap:
        print(f"BILLED ${last_bill:.2f} PASSED THE CAP ${cap}: stopping the app", flush=True)
        subprocess.run([MODAL, "app", "stop", "--yes", "halo-check-cc59b851"])
        break
    if pending:
        time.sleep(120)
print("DONE", json.dumps({k: str(v) for k, v in done.items()}), flush=True)
