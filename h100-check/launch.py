"""Launch the Dec 10 H100 check from settings.env (HEAD_COMMIT=<sha> plus HALO_*=... overrides).

  python launch.py --settings ../settings.env              # check out the head, write trees/sides, print the plan
  python launch.py --settings ../settings.env --dry        # also deploy and run the CPU dry run (no GPU)
  python launch.py --settings ../settings.env --tag h1 --go  # deploy and spawn run8 (refuses while another app runs tasks)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODAL = os.environ.get("MODAL_BIN", str(Path.home() / "venv/bin/modal"))
APP = "halo-h100-b84"
TREES_DIR = HERE.parent / "trees"
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
LOOP_BUDGET_MIN = 53.0

PLAN = [
    "base:8192x1", "head:8192x1",
    "base:4096x7", "head:4096x7",
    "base:8192x3", "head:8192x3",
    "base:1024x16", "head:1024x16",
    "base:2048x12", "head:2048x12",
    "base:16384x1", "head:16384x1",
    "base:2048x1", "head:2048x1",
    "head:32768x1",
]


def read_settings(path: Path) -> tuple[str, dict]:
    commit, env = None, {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key == "HEAD_COMMIT":
            commit = value
        elif key.startswith("HALO_"):
            env[key] = value
        else:
            raise SystemExit(f"settings.env: unexpected line {raw!r}")
    if not commit:
        raise SystemExit("settings.env has no HEAD_COMMIT")
    return commit, env


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def prepare(settings: Path) -> tuple[dict, dict]:
    commit, env = read_settings(settings)
    head = TREES_DIR / "head"
    base = TREES_DIR / "base"
    git("fetch", "-q", "origin", cwd=head)
    full = git("rev-parse", commit, cwd=head)
    if git("rev-parse", "HEAD", cwd=head) != full:
        git("checkout", "-q", "--detach", full, cwd=head)
    branches = git("branch", "-r", "--contains", full, cwd=head)
    if "origin/cleanup/merged" not in branches:
        print(f"WARNING: {full[:8]} is not on origin/cleanup/merged ({branches or 'no remote branch'})")
    for name, tree, want in (("head", head, full), ("base", base, BASE)):
        if git("rev-parse", "HEAD", cwd=tree) != want or git("status", "--porcelain", cwd=tree):
            raise SystemExit(f"{name} tree at {tree} is not clean at {want[:8]}")
    trees = {"head": {"path": str(head), "branch": "cleanup/merged", "commit": full},
             "base": {"path": str(base), "branch": None, "commit": BASE}}
    sides = {"head": {"tree": "head", "env": env}, "base": {"tree": "base", "env": {}}}
    (HERE / "trees.json").write_text(json.dumps(trees, indent=1) + "\n")
    (HERE / "sides.json").write_text(json.dumps(sides, indent=1) + "\n")
    return trees, sides


def running_apps() -> list[dict]:
    out = subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True, check=True).stdout
    return [a for a in json.loads(out)
            if int(a.get("Tasks") or a.get("tasks") or 0) > 0 and "stopped" not in str(a.get("State") or a.get("state"))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", required=True)
    parser.add_argument("--tag", default="h1")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--entries", help="comma list instead of the plan")
    parser.add_argument("--allow", default="", help="comma list of app names (CPU-only) that may run alongside")
    args = parser.parse_args()
    trees, sides = prepare(Path(args.settings))
    entries = args.entries.split(",") if args.entries else PLAN
    print(f"head {trees['head']['commit'][:8]} env {sides['head']['env']}; base {BASE[:8]}")
    print(f"{len(entries)} entries, loop budget {LOOP_BUDGET_MIN} min (shared across attempts): {','.join(entries)}")
    if not (args.dry or args.go):
        print("(plan only)")
        return
    if args.go:
        allowed = {APP, *filter(None, args.allow.split(","))}
        busy = [a for a in running_apps() if a.get("description") not in allowed]
        if busy:
            raise SystemExit(f"another app has running tasks, one 8-GPU job at a time: {busy}")
    import modal

    subprocess.run([MODAL, "deploy", str(HERE / "h100_modal.py")], check=True, cwd=HERE)
    with (HERE / "calls.txt").open("a") as log:
        if args.dry:
            call = modal.Function.from_name(APP, "dry").spawn(entries=",".join(entries), tag=f"dry-{args.tag}")
            log.write(f"{time.strftime('%F %T')} dry {args.tag} {call.object_id}\n")
            print(f"dry: {call.object_id}")
        if args.go:
            call = modal.Function.from_name(APP, "run8").spawn(runs=",".join(entries), tag=args.tag,
                                                                budget_min=LOOP_BUDGET_MIN)
            log.write(f"{time.strftime('%F %T')} run8 {args.tag} entries={len(entries)} {call.object_id}\n")
            print(f"run8: {call.object_id}")


if __name__ == "__main__":
    sys.exit(main())
