#!/bin/bash
# Usage: wait_for.sh <tag>...: exits once every /research/2026-12-10-endstage/ci/<tag>.out exists on halo-runs (or 70 min).
export PATH=$HOME/.local/bin:$PATH
end=$((SECONDS+4200))
while [ $SECONDS -lt $end ]; do
  have=$(timeout 60 modal volume ls halo-runs /research/2026-12-10-endstage/ci 2>/dev/null)
  ok=1; for t in "$@"; do echo "$have" | grep -q "/$t.out" || ok=0; done
  [ $ok = 1 ] && { echo "done: $*"; exit 0; }
  sleep 30
done
echo "timeout: $*"; exit 1
