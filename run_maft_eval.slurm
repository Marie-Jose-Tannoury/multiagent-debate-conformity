#!/bin/bash
# Multiagent Finetuning, step 3: debate with the 6 fine-tuned agents on the TEST
# questions, a vote from the 3 generators, and the learned judge on all runs.
#SBATCH --job-name=maft-eval
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
A="$WORK/adapters/$TAG"
cd "$WORK"
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"
SERVE_ARGS="--served-model-name base --enable-lora --max-lora-rank 16 --max-loras 7 --lora-modules \
g1=$A-maft-gen_1 g2=$A-maft-gen_2 g3=$A-maft-gen_3 c1=$A-maft-critic_1 c2=$A-maft-critic_2 c3=$A-maft-critic_3 judge=$A-judge"
source "$WORK/_serve.inc"
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
OUT="runs/$TAG-maft"
python experiments.py --mode debate --agents 3 --rounds 4 --n_questions 500 \
    --round_models "g1,g2,g3;c1,c2,c3" --out "$OUT/debate_a3_r4.json"
python experiments.py --mode sample --agents 12 --n_questions 500 \
    --sample_models "g1,g2,g3" --out "$OUT/sample_12.json"
python judge_eval.py --model judge runs/$TAG/debate_a3_r4.json runs/$TAG/sample_12.json \
    "$OUT/debate_a3_r4.json" "$OUT/sample_12.json" | tee "runs/$TAG/judge_results.txt"
kill $SERVER_PID
echo "Done."
