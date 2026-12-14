#!/bin/bash
# Usage: wait_final.sh <tag> [dry|cold|gpu] [max-hours]: exits once the final job's exit.json is on halo-runs.
export PATH=$HOME/.local/bin:$PATH
tag=$1; mode=${2:-gpu}; hours=${3:-7}
case $mode in dry) dir=/results/final/$tag-dry;; cold) dir=/results/final/$tag-cold;; *) dir=/results/final/$tag;; esac
end=$((SECONDS + hours * 3600))
while [ $SECONDS -lt $end ]; do
  timeout 60 modal volume ls halo-runs $dir 2>/dev/null | grep -q "exit.json" && { echo "done: $dir"; exit 0; }
  sleep 120
done
echo "timeout: $dir"; exit 1
