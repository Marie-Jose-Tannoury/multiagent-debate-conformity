#!/bin/bash
# Submits the four new experiments. Run from ~/debate_project:  bash submit_v10.sh
set -e
cd "$HOME/debate_project"
grep -q "qtype" llm_multiagent_debate/beyond/hotpot_split.py || { echo "Unpack v10 first (hotpot_split.py is old)."; exit 1; }
grep -q "hold_ratio" llm_multiagent_debate/gsm/build_dpo_data.py || { echo "Unpack v10 first (build_dpo_data.py is old)."; exit 1; }
Q1=Qwen/Qwen2.5-1.5B-Instruct

# 2. Probe "does the network know who is right?" (CPU)
sbatch run_probe_right_cpu.slurm

# 3. HotpotQA, 500 comparison questions, split evidence (GPU): 7B first, then 3B
sbatch --export=ALL,TASK=hotpotcmp,MODEL=Qwen/Qwen2.5-7B-Instruct run_beyond.slurm
sbatch --export=ALL,TASK=hotpotcmp,MODEL=Qwen/Qwen2.5-3B-Instruct run_beyond.slurm

# 4. DPO trade-off sweep (GPU): each training job, then its evaluation
#    (real-peer conformity and accepting fixes + debate accuracy)
train_eval() {   # $1 = variant name, $2 = extra --export settings
    T=$(sbatch --parsable --export=ALL,MODEL=$Q1,VARIANT=$1$2 run_train_dpo.slurm)
    sbatch --dependency=afterok:$T --export=ALL,MODEL=$Q1,VARIANT=$1,EXPS=natural+debate run_eval_dpo.slurm
    echo "  $1: training $T"
}
train_eval dpo_hold       ",BUILD_ARGS=--accept_ratio=0"
train_eval dpo_accept05   ",BUILD_ARGS=--accept_ratio=0.5"
train_eval dpo_acceptonly ",BUILD_ARGS=--hold_ratio=0"
train_eval dpo_lr5e5      ",TRAIN_ARGS=--lr=5e-5"

squeue -u "$USER"
