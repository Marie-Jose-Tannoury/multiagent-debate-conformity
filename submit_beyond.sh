#!/bin/bash
# Submits every "beyond math" run. Run from ~/debate_project:  bash submit_beyond.sh
cd "$HOME/debate_project"
mkdir -p logs
for m in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct; do
    sbatch --export=ALL,TASK=mmlu,MODEL=$m run_beyond.slurm
done
sbatch --export=ALL,TASK=bio,MODEL=Qwen/Qwen2.5-7B-Instruct run_beyond.slurm
J3=$(sbatch --parsable --export=ALL,TASK=bio,MODEL=Qwen/Qwen2.5-3B-Instruct run_beyond.slurm)
sbatch --dependency=afterok:$J3 --export=ALL,TASK=judge run_beyond.slurm
squeue -u "$USER"
