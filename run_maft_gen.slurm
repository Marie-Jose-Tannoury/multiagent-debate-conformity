#!/bin/bash
# Multiagent Finetuning, step 1: debates on GSM8K TRAINING questions (base 1.5B).
#SBATCH --job-name=maft-gen
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
N=${N:-1500}
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
cd "$WORK"
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"
SERVE_ARGS="--served-model-name debate-model"
source "$WORK/_serve.inc"
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
python experiments.py --mode debate --agents 3 --rounds 4 --n_questions $N \
    --data ../../grade-school-math/grade_school_math/data/train.jsonl \
    --out "runs/$TAG/train_debate_a3_r4.json"
kill $SERVER_PID
echo "Done."
