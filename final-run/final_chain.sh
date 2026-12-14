#!/bin/bash
# Wait for the parent's SHA, bundle it, dry run on CPU, then the GPU preview run at cap $CAP, then the watcher.
set -uo pipefail
export PATH=/home/blob/venv/bin:$PATH
cd /workspace/b84-final
CAP=${CAP:-200}
log() { echo "$(date '+%F %T') $*"; }
until [ -s /workspace/b84-final/SHA ] && grep -qE '^[0-9a-f]{40}$' /workspace/b84-final/SHA; do sleep 20; done
sha=$(cat SHA); tag=${sha:0:8}-pv1
log "SHA $sha, tag $tag"
./make_bundle.sh "$sha" || { log "BUNDLE REFUSED"; exit 2; }
dry_id=$(python launch.py dry "$tag" "$CAP" | tail -1)
log "dry call $dry_id"
python getcall.py "$dry_id" 1500 | tee dry-result.txt
modal volume get halo-runs "/results/final/$tag-dry/job.log" "dry-$tag.log" >/dev/null 2>&1
grep -q "RESULT {'sha': '$sha', 'preview_rc': 1}" dry-result.txt \
  && grep -q '"dirty": \[\]' "dry-$tag.log" && grep -q '"kit_diff": ""' "dry-$tag.log" \
  && grep -q 'this process sees 0' "dry-$tag.log" && grep -q 'FALL_BACK True' "dry-$tag.log" \
  || { log "DRY RUN FAILED: see dry-$tag.log"; exit 3; }
log "dry ok"
gpu_id=$(python launch.py gpu "$tag" "$CAP" | tail -1)
[[ $gpu_id == fc-* ]] || { log "GPU LAUNCH FAILED: $gpu_id"; exit 4; }
log "gpu call $gpu_id"
echo "$tag $gpu_id" > gpu-call.txt
python watch.py "$gpu_id" "$CAP" "$tag"
log "chain done"
