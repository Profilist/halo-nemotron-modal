#!/bin/bash
# Wait until settings.env exists and no other Modal app runs tasks, then spawn the H100 job.
export PATH=/home/blob/venv/bin:$PATH
cd /workspace/b84-h100/job
while true; do
  if [ -s /workspace/b84-h100/settings.env ]; then
    busy=$(modal app list --json | python3 -c "import json,sys; print(sum(1 for a in json.load(sys.stdin) if int(a.get('tasks') or 0)>0 and a['description']!='halo-h100-b84'))")
    if [ "$busy" = "0" ]; then break; fi
    echo "$(date +%T) settings.env present, $busy app(s) still running tasks"
  fi
  sleep 30
done
echo "$(date +%T) launching"; cat /workspace/b84-h100/settings.env
python launch.py --settings /workspace/b84-h100/settings.env --tag h1 --go 2>&1 | tail -8
