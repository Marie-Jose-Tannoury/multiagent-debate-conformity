#!/bin/bash
# Second run of the main GSM8K comparison (Qwen 1.5B): same 500 questions, new
# samples, to check that debate vs. vote is not a fluke of one sampling run.
#SBATCH --job-name=rep2
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
cd "$WORK"
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"
SERVE_ARGS="--served-model-name debate-model"
source "$WORK/_serve.inc"
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
OUT="runs/$TAG-rep2"
python experiments.py --mode debate --agents 3 --rounds 4 --n_questions 500 --out "$OUT/debate_a3_r4.json"
python experiments.py --mode sample --agents 12 --n_questions 500 --out "$OUT/sample_12.json"
kill $SERVER_PID
echo "Done."
