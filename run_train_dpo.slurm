#!/bin/bash
# DPO fine-tuning against conformity: builds preference pairs from the
# conformity run on GSM8K training questions, then trains LoRA adapters.
# Submit after the training-data job, so it starts when that one succeeds:
#   sbatch --dependency=afterok:<jobid of the SPLIT=train conformity job> run_train_dpo.slurm
#SBATCH --job-name=train-dpo
#SBATCH --time=24:00:00
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out

MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
cd "$WORK/llm_multiagent_debate/gsm"
module load python/3.11.13
source "$WORK/venv_vllm/bin/activate"

python build_dpo_data.py "runs/$TAG/conformity_train.jsonl" --out "runs/$TAG/dpo"
python train_dpo.py --model "$MODEL" --data "runs/$TAG/dpo" --output "$WORK/adapters/$TAG-dpo"
