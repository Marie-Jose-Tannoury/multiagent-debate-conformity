#!/bin/bash
# Queues the extra fine-tuning experiments. Run on the login node from
# ~/debate_project:   bash submit_dpo_extra.sh
set -e
cd "$HOME/debate_project"
grep -q "peer_source" llm_multiagent_debate/gsm/conformity.py \
    || { echo "conformity.py is an old version: unpack the new archive first."; exit 1; }
[ -f llm_multiagent_debate/gsm/train_sft.py ] || { echo "train_sft.py missing."; exit 1; }

Q1=Qwen/Qwen2.5-1.5B-Instruct
Q3=Qwen/Qwen2.5-3B-Instruct

# 1. Fair voting baseline (12 independent answers) for the fine-tuned models,
#    plus the shortcut test (real solutions as peers) for DPO-1.5B
sbatch --export=ALL,MODEL=$Q1,VARIANT=dpo,EXPS=sample+natural run_eval_dpo.slurm
sbatch --export=ALL,MODEL=$Q3,VARIANT=dpo,EXPS=sample run_eval_dpo.slurm

# 2. Stubborn prompt on 1.5B (debate + conformity), to compare with DPO
sbatch --export=ALL,MODEL=$Q1 run_stubborn.slurm

# 3. Shortcut test on the base 1.5B model (reference for the DPO numbers)
sbatch --export=ALL,MODEL=$Q1,PEERS=natural_self run_conformity.slurm
sbatch --export=ALL,MODEL=$Q1,PEERS=natural_other run_conformity.slurm

# 4. SFT control: train on chosen answers only, then evaluate
SFT=$(sbatch --parsable --export=ALL,MODEL=$Q1 run_train_sft.slurm)
sbatch --dependency=afterok:$SFT --export=ALL,MODEL=$Q1,VARIANT=sft run_eval_dpo.slurm

# 5. Accept-weighted DPO: twice the weight on accepting correct help
ACC=$(sbatch --parsable --export=ALL,MODEL=$Q1,VARIANT=dpo_accept2,BUILD_ARGS=--accept_ratio=2 run_train_dpo.slurm)
sbatch --dependency=afterok:$ACC --export=ALL,MODEL=$Q1,VARIANT=dpo_accept2 run_eval_dpo.slurm

squeue -u "$USER" -o "%.10i %.12j %.9T %.25R"
