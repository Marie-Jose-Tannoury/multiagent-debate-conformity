#!/bin/bash
# Submits the HotpotQA split-evidence runs. Run from ~/debate_project:  bash submit_hotpot.sh
cd "$HOME/debate_project"
for m in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do
    sbatch --export=ALL,TASK=hotpot,MODEL=$m run_beyond.slurm
done
squeue -u "$USER"
