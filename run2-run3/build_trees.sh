#!/bin/bash
# Check out each run2/<name> branch from origin into its own worktree and write trees.json (read by run2_modal.py:
# tree name in the image -> local path, branch, commit) and tests.json (the CPU tests each arm branch touches, which
# the dry run runs in the image).
#
#   REPO=<a clone of Profilist/halo-private> DEST=<dir for the worktrees> ./build_trees.sh
#
# If origin/work moved past run2/head, rebuild the branches first (see plan.md, "If work moves") and rerun this.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-/workspace/s-c976d8e3/halo}
DEST=${DEST:-/workspace/s-c976d8e3/trees}
cd "$REPO"
git fetch -q origin
mkdir -p "$DEST"
work=$(git rev-parse origin/work)
head=$(git rev-parse origin/run2/head)
[ "$work" = "$head" ] || echo "WARNING: origin/work is $(git rev-parse --short=8 origin/work), run2/head is $(git rev-parse --short=8 origin/run2/head)" >&2
# image name -> branch suffix
declare -A TREES=([code]=head [base]=base [lazy]=lazy [agmoe]=agmoe [tbo]=tbo [adam8]=adam8 [shmx]=shmx [fan]=fan [fmsr]=fmsr [ncclpool]=ncclpool [cand]=cand)
json="{"
for name in code base lazy agmoe tbo adam8 shmx fan fmsr ncclpool cand; do
  b=${TREES[$name]}
  ref="origin/run2/$b"; [ "$b" = cand ] && ref=origin/ship/candidate
  sha=$(git rev-parse "$ref")
  dir="$DEST/$b"
  if [ -d "$dir" ]; then
    git -C "$dir" checkout -q --detach "$sha"
  else
    git worktree add -q --detach "$dir" "$sha"
  fi
  [ -z "$(git -C "$dir" status --porcelain)" ] || { echo "$dir has local changes" >&2; exit 1; }
  echo "$name -> $dir run2/$b $(git rev-parse --short=8 "$sha")"
  json+="\"$name\": {\"path\": \"$dir\", \"branch\": \"${ref#origin/}\", \"commit\": \"$sha\"},"
done
echo "${json%,}}" | python3 -m json.tool > "$HERE/trees.json"
# The CPU tests each arm branch adds or changes since its merge base with the head, plus the optimizer and next-forward-gather tests the
# lazy merge sits beside (fsdp/opt-overlap, r3/robustness's SM90 launch, r3/step-tail-logging).
python3 - "$REPO" "$HERE/tests.json" <<'EOF'
import json, subprocess, sys
repo, out = sys.argv[1:]
tests = {}
for name in ("lazy", "agmoe", "tbo", "adam8", "shmx", "fan", "fmsr", "ncclpool"):
    files = subprocess.run(["git", "-C", repo, "diff", "--name-only", f"origin/run2/head...origin/run2/{name}", "--",
                            "tests/cpu"], capture_output=True, text=True, check=True).stdout.split()
    tests[name] = sorted(f for f in files if f.endswith(".py") and "/test_" in f)
tests["lazy"] = sorted(set(tests["lazy"]) | {"tests/cpu/optimizers/test_adamw_bf16_lead_hook.py",
                                             "tests/cpu/optimizers/test_adamw_bf16_fused_launch.py",
                                             "tests/cpu/parallelism/test_fsdp2_next_forward_gathers.py",
                                             "tests/cpu/trainers/test_step_tail_reads.py",
                                             "tests/cpu/trainers/test_metric_host_reads.py"})
# The head's own new tests where it is a branch on top of work (port/r4-int: round 4's merges).
tests["code"] = sorted(f for f in subprocess.run(["git", "-C", repo, "diff", "--name-only", "origin/work...origin/run2/head",
                                                 "--", "tests/cpu"], capture_output=True, text=True, check=True).stdout.split()
                       if f.endswith(".py") and "/test_" in f)
# ... and the file round 4 broke on CPU before 4cc4c14d (the combine backward's capture check).
tests["code"] = sorted(set(tests["code"]) | {"tests/cpu/parallelism/test_ep_mxfp8_backward_dispatch.py",
                                             "tests/cpu/diagnostics/test_fallback_scan.py", "tests/cpu/test_fallbacks.py",
                                             # round 5 on the head (b388a42a): the pinned grad norm and the vocab-parallel embedding
                                             "tests/cpu/callbacks/test_gradient_checkpointing_plan.py",
                                             "tests/cpu/conventions/test_import_layering.py",
                                             "tests/cpu/parallelism/test_vocab_parallel_embedding.py",
                                             "tests/cpu/trainers/test_step_tail_grad_norm.py",
                                             })
# Trees whose merge onto the head resolved conflicts beside fallback/loud: its tests and the files they touch.
tests["shmx"] = sorted(set(tests["shmx"]) | {"tests/cpu/models/test_nemotron_h_mxfp8_projections.py",
                                             "tests/cpu/test_fallbacks.py"})
tests["adam8"] = sorted(set(tests["adam8"]) | {"tests/cpu/test_fallbacks.py"})
tests["agmoe"] = sorted(set(tests["agmoe"]) | {"tests/cpu/test_fallbacks.py"})
json.dump(tests, open(out, "w"), indent=1)
print(json.dumps(tests))
EOF
