#!/bin/bash
# SFT control: trains LoRA adapters on the chosen answers of the DPO pairs
# only (no rejected answers). Uses runs/<model>/dpo, built by the DPO job.
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-1.5B-Instruct run_train_sft.slurm
#SBATCH --job-name=train-sft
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
# Some GPU nodes lack libbz2 (needed when vLLM / transformers start);
# setup copies it into $WORK/lib.
export LD_LIBRARY_PATH="${WORK:-$HOME/debate_project}/lib:$LD_LIBRARY_PATH"
source "$WORK/venv_vllm/bin/activate"

python train_sft.py --model "$MODEL" --data "runs/$TAG/dpo" --output "$WORK/adapters/$TAG-sft"
