#!/bin/bash
# Multiagent Finetuning + learned judge: generation -> training -> evaluation
set -e
cd "$HOME/debate_project"
grep -q "round_models" llm_multiagent_debate/gsm/experiments.py || { echo "Unpack v12 first."; exit 1; }
G=$(sbatch --parsable run_maft_gen.slurm)
T=$(sbatch --parsable --dependency=afterok:$G run_maft_train.slurm)
E=$(sbatch --parsable --dependency=afterok:$T run_maft_eval.slurm)
echo "generation $G -> training $T -> evaluation $E"
squeue -u "$USER"
