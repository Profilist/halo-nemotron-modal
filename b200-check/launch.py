"""Launch the Dec 10 check on Modal as spawned calls on a deployed app (they outlive this client).

  python launch.py --cap 68                 # plan and checks only
  python launch.py --cap 68 --tag c1 --go   # deploy, spawn the 2-GPU tests and the 8-GPU run8
  python launch.py --stop                   # stop the app (ends running calls)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schedule  # noqa: E402

MODAL = os.environ.get("MODAL_BIN", str(Path.home() / "venv/bin/modal"))
APP = "halo-check-cc59b851"


def running_apps() -> list[dict]:
    out = subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True, check=True).stdout
    return [a for a in json.loads(out) if int(a.get("tasks") or 0) > 0 and "stopped" not in str(a.get("state"))]


def check_trees() -> list[str]:
    notes = []
    for name, info in json.loads((HERE / "trees.json").read_text()).items():
        actual = subprocess.run(["git", "-C", info["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", info["path"], "status", "--porcelain"], capture_output=True, text=True).stdout
        if actual != info["commit"] or dirty:
            notes.append(f"{name}: {info['path']} at {actual[:8]}{' with changes' if dirty else ''}, want {info['commit'][:8]}")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag")
    parser.add_argument("--cap", type=float, required=False)
    parser.add_argument("--optional", action="store_true")
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--no-tests", action="store_true")
    parser.add_argument("--tests-ref", help="instead of the full test call: these -k tests on the ref tree")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    if args.stop:
        subprocess.run([MODAL, "app", "stop", "--yes", APP], check=False)
        return
    entries = schedule.plan(args.optional)
    price = schedule.price(entries)
    cap = args.cap or price["cap_usd"]
    timeout_min = cap / schedule.GPU_RATE_PER_MIN - schedule.COLD_START_MIN[1]
    budget = timeout_min - 1.0
    print(f"{len(entries)} entries, expected {price['function_min']} function min, bill ~${price['bill_usd']}, "
          f"cap ${cap:.0f} -> timeout {timeout_min:.1f} min, loop budget {budget:.1f} min (shared across attempts)")
    elapsed = 0.0
    for entry, need in zip(entries, schedule.need_min(entries).values()):
        if elapsed + need > budget:
            print(f"WARNING: at the planned minutes the budget leaves out {entry} and after")
            break
        elapsed += need / 1.1
    for note in check_trees():
        print(f"WARNING: {note}")
    busy = running_apps()
    for a in busy:
        print(f"RUNNING: {a}")
    if not args.go:
        print("(plan only)")
        return
    if busy:
        raise SystemExit("another app has running tasks: one 8-GPU job at a time")
    import modal

    (HERE / "runs.txt").write_text(",".join(entries) + "\n")
    subprocess.run([MODAL, "deploy", str(HERE / "check_modal.py")], env={**os.environ, "CAP_USD": str(cap)},
                   check=True, cwd=HERE)
    with (HERE / "calls.txt").open("a") as log:
        if not args.no_tests:
            kw = {"tag": args.tag}
            if args.tests_ref:
                kw.update(tree="ref", tests=args.tests_ref, gnorm=False, name="gputests_ref")
            t = modal.Function.from_name(APP, "gputests").spawn(**kw)
            log.write(f"{time.strftime('%F %T')} gputests {args.tag} {t.object_id}\n")
            print(f"gputests: {t.object_id}")
        call = modal.Function.from_name(APP, "run8").spawn(runs=",".join(entries), tag=args.tag, budget_min=budget)
        log.write(f"{time.strftime('%F %T')} run8 {args.tag} cap={cap:.0f} entries={len(entries)} {call.object_id}\n")
        print(f"run8: {call.object_id}")


if __name__ == "__main__":
    main()
