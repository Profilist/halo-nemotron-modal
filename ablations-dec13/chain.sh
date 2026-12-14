#!/bin/bash
# GPU launch at cap $CAP, then the watcher (stops the app if this job's bill passes the cap), then the analysis.
set -uo pipefail
export PATH=/home/blob/venv/bin:$PATH
cd /workspace/abl-ee6bb45b
CAP=${CAP:-90}; tag=${TAG:-ced0053d-abl1}
log() { echo "$(date '+%F %T') $*"; }
gpu_id=$(python launch.py gpu "$tag" "$CAP" | tail -1)
[[ $gpu_id == fc-* ]] || { log "GPU LAUNCH FAILED: $gpu_id"; exit 4; }
log "gpu call $gpu_id"
echo "$tag $gpu_id" > gpu-call.txt
python watch.py "$gpu_id" "$CAP" "$tag"
log "gpu done; analysis"
an_id=$(python launch.py analyze "$tag" "$CAP" | tail -1)
python getcall.py "$an_id" 1700
mkdir -p fetched && modal volume get --force halo-runs "/results/ablations/$tag" fetched/ >/dev/null 2>&1
log "chain done"
