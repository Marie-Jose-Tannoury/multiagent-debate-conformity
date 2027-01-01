#!/bin/bash
# Overview of all project jobs:  bash status.sh
cd "$HOME/debate_project"
RUNS=llm_multiagent_debate/gsm/runs

echo "=== Running and waiting jobs"
squeue -u "$USER" -o "%.10i %.12j %.9T %.10M %.25R"

echo
echo "=== Jobs that ended in the last 2 days (look for FAILED / TIMEOUT / OUT_OF_MEMORY)"
sacct -u "$USER" -S "$(date -d '2 days ago' +%F)" -X -n \
      -o JobID,JobName%12,State%14,Elapsed | grep -v "RUNNING\|PENDING"

echo
echo "=== Progress of running jobs"
for id in $(squeue -u "$USER" -h -t RUNNING -o "%i"); do
    log=$(ls logs/*_"$id".out 2>/dev/null | head -1)
    [ -z "$log" ] && continue
    model=$(grep -m1 "Server ready\|Both servers ready" "$log" | sed 's/Server ready with //')
    # tqdm writes progress with carriage returns; keep only the latest update
    last=$(tail -c 3000 "$log" | tr '\r' '\n' | grep -v '^\s*$' | tail -1)
    echo "[$id] ${model:-server starting...}"
    echo "    $last"
done

echo
echo "=== Result files"
find "$RUNS" -name "*.json*" ! -name "*_config.json" -printf "%TY-%Tm-%Td %TH:%TM  %8s B  %p\n" 2>/dev/null \
    | sed "s#$RUNS/##" | sort -k4

echo
echo "=== Disk space"
myquota 2>/dev/null | grep -i "home" || quota -s
