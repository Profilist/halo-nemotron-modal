#!/bin/bash
# Usage: make_bundle.sh <sha>: bundle cleanup/merged at <sha> (refusing if the branch tip differs) into bundle/.
set -euo pipefail
cd /workspace/b84-final
sha=$1
git -C repo fetch -q origin cleanup/merged
tip=$(git -C repo rev-parse origin/cleanup/merged)
[ "$tip" = "$sha" ] || { echo "cleanup/merged is at $tip, not $sha"; exit 2; }
git -C repo merge-base --is-ancestor db5cca3f2f529557a50dc9c76d116469dfbbdb32 "$sha"
[ -z "$(git -C repo diff --stat db5cca3f2f529557a50dc9c76d116469dfbbdb32 "$sha" -- scripts/benchmarks/reference/)" ]
mkdir -p bundle; rm -f bundle/final.bundle
git -C repo branch -f final-b84 "$sha"
git -C repo bundle create ../bundle/final.bundle final-b84 2>&1 | tail -1
echo "$sha" > bundle/SHA
git -C repo bundle verify ../bundle/final.bundle 2>&1 | tail -1
