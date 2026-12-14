"""Watch the H100 job: billed cost of app halo-h100-b84, a wall-clock estimate from its first running task, and the
summary; stop the app at $39.5 either way. Exits when done.txt appears, the app stops running tasks, or it stops it."""
import json, subprocess, sys, time
from pathlib import Path
import modal

MODAL = "/home/blob/venv/bin/modal"
APP = "halo-h100-b84"
TAG = sys.argv[1] if len(sys.argv) > 1 else "h1"
ROOT = f"/research/2026-12-10-h100/{TAG}"
RATE = 0.645  # $ per minute, 8x H100 plus CPU and memory
STOP_AT = 39.5
LOG = Path("/workspace/b84-h100/monitor.log")
vol = modal.Volume.from_name("halo-runs")


def log(msg):
    line = f"{time.strftime('%T')} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def app_row():
    d = json.loads(subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True).stdout or "[]")
    rows = [a for a in d if a["description"] == APP]
    return rows[0] if rows else None


def billed(app_id):
    try:
        out = subprocess.run([MODAL, "billing", "report", "--for", "today", "--resolution", "h", "--show-resources",
                              "--json"], capture_output=True, text=True, timeout=120).stdout
        rows = json.loads(out)
        return sum(float(r["cost"]) for r in rows if r["object_id"] == app_id), \
            sorted({r["resource"] for r in rows if r["object_id"] == app_id})
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def read(path):
    try:
        return b"".join(vol.read_file(path)).decode()
    except Exception:  # noqa: BLE001
        return None


first_running = None
seen_lines = 0
base_cost = None
while True:
    row = app_row()
    tasks = int(row.get("tasks") or 0) if row else 0
    if tasks > 0 and first_running is None:
        first_running = time.time()
        log(f"app running tasks ({row['app_id']})")
    cost, res = billed(row["app_id"]) if row else (None, None)
    est = (time.time() - first_running) / 60 * RATE if first_running else 0.0
    summary = read(f"{ROOT}/summary.jsonl") or ""
    lines = summary.splitlines()
    for raw in lines[seen_lines:]:
        s = json.loads(raw)
        log("LAUNCH " + json.dumps({k: s.get(k) for k in ("entry", "rc", "minutes", "at_min", "median_step_ms",
                                                          "peak_allocated", "peak_reserved", "flag")}))
    seen_lines = len(lines)
    log(f"tasks={tasks} billed=${cost if cost is None else round(cost, 2)} est=${est:.2f} launches={seen_lines}")
    if (cost is not None and cost >= STOP_AT) or est >= STOP_AT + 2:
        log(f"STOPPING the app at billed ${cost} / estimate ${est:.2f}")
        subprocess.run([MODAL, "app", "stop", APP, "--yes"])
        break
    if read(f"{ROOT}/done.txt"):
        log("done.txt present")
        break
    if first_running and tasks == 0:
        log("app has no running tasks any more")
        break
    time.sleep(60)
time.sleep(90)
cost, res = billed(row["app_id"]) if row else (None, None)
log(f"final billed so far ${cost} ({res})")
