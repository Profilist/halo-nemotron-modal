"""Launch run2 on Modal as a spawned call on a deployed app, which outlives this client (`modal run --detach` dies with
its launching client), or run its CPU dry run the same way.

  python launch.py --tier A --tag a --cap 184            # the plan and its checks only: nothing deploys
  python launch.py --tier A --tag a --cap 184 --go       # deploy with that cap's timeout, spawn run8, print the call
  python launch.py --dry --tag dry                       # deploy, spawn the CPU dry run over every entry, wait for it
  python launch.py --stop                                # stop the deployed app (ends a running call)

Before --go: no other 8-GPU job of ours may run (one at a time). The check refuses while another halo app has running
tasks; --force overrides it once you have looked. Modal tokens come from ~/.modal.toml or MODAL_TOKEN_ID/SECRET.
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
APP = "halo-run2-c976d8e3"


def running_apps() -> list[dict]:
    out = subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True, check=True).stdout
    apps = json.loads(out)
    busy = []
    for a in apps:
        tasks = int(a.get("Tasks") or a.get("tasks") or 0)
        state = str(a.get("State") or a.get("state") or "")
        if tasks > 0 and "stopped" not in state:
            busy.append(a)
    return busy


def check_trees() -> list[str]:
    trees = json.loads((HERE / "trees.json").read_text())
    notes = []
    for name, info in trees.items():
        actual = subprocess.run(["git", "-C", info["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", info["path"], "status", "--porcelain"], capture_output=True, text=True).stdout
        if actual != info["commit"] or dirty:
            notes.append(f"{name}: {info['path']} is at {actual[:8]}{' with changes' if dirty else ''}, trees.json says "
                         f"{info['commit'][:8]}: rerun build_trees.sh")
    repo = Path(trees["code"]["path"])
    subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin"], check=False)
    work = subprocess.run(["git", "-C", str(repo), "rev-parse", "origin/work"], capture_output=True, text=True).stdout.strip()
    if work and work != trees["code"]["commit"]:
        notes.append(f"origin/work moved to {work[:8]} since run2/head {trees['code']['commit'][:8]}: rebuild the run2 "
                     f"branches (plan.md, 'If work moves') or launch on the older head knowingly")
    return notes


def deploy(cap: float) -> None:
    env = {**os.environ, "CAP_USD": str(cap)}
    subprocess.run([MODAL, "deploy", str(HERE / "run2_modal.py")], env=env, check=True, cwd=HERE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["A", "B", "C"])
    parser.add_argument("--runs-file", help="a comma-separated run list instead of a tier")
    parser.add_argument("--tag")
    parser.add_argument("--cap", type=float, help="dollars; sets the function timeout (cap / 1.083 - 9 min)")
    parser.add_argument("--go", action="store_true", help="deploy and spawn the GPU job")
    parser.add_argument("--dry", action="store_true", help="deploy and run the CPU dry run over the full list")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--force", action="store_true", help="launch although another halo app has running tasks")
    args = parser.parse_args()

    if args.stop:
        subprocess.run([MODAL, "app", "stop", "--yes", APP], check=False)
        return
    import modal

    if args.dry:
        entries, _ = schedule.master()
        if args.runs_file:  # the dry run over a given list (run3's), with the master list's entries too
            extra = Path(args.runs_file).read_text().strip().split(",")
            entries = entries + [e for e in extra if e not in set(entries)]
        tests = (HERE / "tests.json").read_text()
        deploy(cap=60)
        call = modal.Function.from_name(APP, "dry").spawn(runs=",".join(entries), tag=args.tag or "dry", tests=tests)
        print(f"dry run spawned: {call.object_id}; results/run2/{args.tag or 'dry'}/dry.log on halo-runs", flush=True)
        (HERE / "calls.txt").open("a").write(f"{time.strftime('%F %T')} dry {args.tag} {call.object_id}\n")
        print(f"dry run exit code: {call.get(timeout=3600)}")
        return

    if args.runs_file:
        entries = Path(args.runs_file).read_text().strip().split(",")
    else:
        entries = schedule.tier(args.tier)
    price = schedule.price(entries)
    cap = args.cap or price["cap_usd"]
    timeout_min = cap / schedule.GPU_RATE_PER_MIN - schedule.COLD_START_MIN[1]
    budget = timeout_min - 1.0  # a minute for the last commit before the timeout
    print(f"{len(entries)} entries, expected {price['function_min']} function min, bill ~${price['bill_usd']}, "
          f"cap ${cap:.0f} -> timeout {timeout_min:.1f} min, loop budget {budget:.1f} min")
    skipped = []
    elapsed = 0.0
    for entry, need in zip(entries, schedule.need_min(entries).values()):
        if elapsed + need > budget:
            skipped.append(entry)
        else:
            elapsed += need / 1.1
    if skipped:
        print(f"WARNING: at the planned minutes the cap leaves {len(skipped)} entries out, from {skipped[0]}")
    notes = check_trees()
    for note in notes:
        print(f"WARNING: {note}")
    busy = running_apps()
    for a in busy:
        print(f"RUNNING: {a}")
    if not args.go:
        print("(plan only; --go deploys and spawns)")
        return
    if not args.tag:
        raise SystemExit("--tag is required with --go")
    if any(APP not in json.dumps(a) for a in busy) and not args.force:
        raise SystemExit("another app has running tasks (above): one 8-GPU job at a time; --force once you have looked")
    deploy(cap)
    call = modal.Function.from_name(APP, "run8").spawn(runs=",".join(entries), tag=args.tag, budget_min=budget)
    line = f"{time.strftime('%F %T')} run8 {args.tag} cap={cap:.0f} entries={len(entries)} {call.object_id}"
    (HERE / "calls.txt").open("a").write(line + "\n")
    print(line)
    print(f"follow: {MODAL} app logs {APP}   |  results/run2/{args.tag}/summary.jsonl on halo-runs")
    print(f"stop:   python launch.py --stop   (or modal.FunctionCall.from_id('{call.object_id}').cancel())")


if __name__ == "__main__":
    main()
