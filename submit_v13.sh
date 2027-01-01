#!/bin/bash
# Mixed teams vs. a compute-matched vote, and a second run of the 1.5B comparison
set -e
cd "$HOME/debate_project"
grep -q "name@url" llm_multiagent_debate/gsm/experiments.py || { echo "Unpack v13 first."; exit 1; }
[ -f _serve.inc ] || { echo "_serve.inc missing: unpack v12 first."; exit 1; }
sbatch run_mixed_vote.slurm
sbatch run_rep2.slurm
squeue -u "$USER"
