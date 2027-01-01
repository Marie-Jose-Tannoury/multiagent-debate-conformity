#!/bin/bash
# Queues the new experiments. Run on the login node from ~/debate_project:
#   bash submit_new.sh
set -e
cd "$HOME/debate_project"

# GSM-Hard data (downloaded once)
if [ ! -s gsm_hard/test.jsonl ]; then
    module load python/3.11.13
    source venv_vllm/bin/activate
    python prepare_gsm_hard.py
    deactivate
fi
grep -qx "gsm_hard/" .gitignore 2>/dev/null || echo "gsm_hard/" >> .gitignore

# 1. Strong + weak agents (Qwen 7B + 1.5B on one GPU)
sbatch run_mixed_sizes.slurm

# 2. Qwen 7B debate experiments on GSM-Hard (harder version of the same task)
sbatch --export=ALL,DATASET=gsm_hard run_experiments.slurm

# 3. Fine-tuning on Qwen 1.5B, the model that conforms most:
#    training data -> DPO training -> evaluation
Q1=Qwen/Qwen2.5-1.5B-Instruct
DATA=$(sbatch --parsable --export=ALL,SPLIT=train,N=2000,MODEL=$Q1 run_conformity.slurm)
TRAIN=$(sbatch --parsable --dependency=afterok:$DATA --export=ALL,MODEL=$Q1 run_train_dpo.slurm)
sbatch --dependency=afterok:$TRAIN --export=ALL,MODEL=$Q1 run_eval_dpo.slurm

squeue -u "$USER" -o "%.10i %.12j %.9T %.25R"
