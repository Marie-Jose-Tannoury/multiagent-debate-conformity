#!/bin/bash
# Queues the remaining experiments in one go. Run on the login node from
# ~/debate_project:   bash submit_more.sh
set -e
cd "$HOME/debate_project"
module load python/3.11.13

# 1. Download Phi-3.5-mini (~7.6 GB). Check your space first with `myquota`.
source venv_vllm/bin/activate
python -c "from huggingface_hub import snapshot_download as d; d('microsoft/Phi-3.5-mini-instruct')"
deactivate

PHI=microsoft/Phi-3.5-mini-instruct
Q7=Qwen/Qwen2.5-7B-Instruct
Q3=Qwen/Qwen2.5-3B-Instruct

# 2. Second model family: the main experiments on Phi
sbatch --export=ALL,MODEL=$PHI run_experiments.slurm
sbatch --export=ALL,MODEL=$PHI run_conformity.slurm

# 3. Stubborn prompt, on the main model and on the model we will fine-tune
sbatch --export=ALL,MODEL=$Q7 run_stubborn.slurm
sbatch --export=ALL,MODEL=$Q3 run_stubborn.slurm

# 4. Mixed-model debate (Qwen-3B + Phi on one GPU)
sbatch run_mixed.slurm

# 5. Fine-tuning data for January: conformity on GSM8K training questions
sbatch --export=ALL,SPLIT=train,N=2000,MODEL=$Q3 run_conformity.slurm

squeue -u "$USER" -o "%.10i %.12j %.8T %.10M"
