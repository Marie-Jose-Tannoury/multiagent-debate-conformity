#!/bin/bash
# Evaluates the DPO-fine-tuned model: the same conformity experiment and
# debates on the TEST questions, served as base model + LoRA adapter.
# Compare with runs/Qwen2.5-3B-Instruct (base model, paper and stubborn prompt).
#   sbatch --dependency=afterok:<jobid of train-dpo> run_eval_dpo.slurm
#SBATCH --job-name=eval-dpo
#SBATCH --time=16:00:00
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out

MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
N=${N:-500}
PORT=${PORT:-8000}
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
ADAPTER="$WORK/adapters/$TAG-dpo"
OUT="runs/$TAG-dpo"
cd "$WORK"
module load python/3.11.13

# 1. Base model with the LoRA adapter, served under the name the scripts use.
source venv_vllm/bin/activate
vllm serve "$MODEL" \
    --served-model-name base \
    --enable-lora --max-lora-rank 16 \
    --lora-modules debate-model="$ADAPTER" \
    --port "$PORT" \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.90 \
    > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
deactivate

for i in $(seq 1 90); do
    if curl -s "localhost:$PORT/v1/models" > /dev/null; then break; fi
    sleep 10
done
if ! curl -s "localhost:$PORT/v1/models" > /dev/null; then
    echo "vLLM server did not start; see logs/vllm_${SLURM_JOB_ID}.log"
    kill $SERVER_PID; exit 1
fi
echo "Server ready with $MODEL + $ADAPTER"

# 2. Same experiments as for the base model
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
python conformity.py --n_questions "$N" --out "$OUT/conformity.jsonl"
python analyze_conformity.py "$OUT/conformity.jsonl"
python experiments.py --n_questions "$N" --mode debate --agents 3 --rounds 4 \
    --out "$OUT/debate_a3_r4.json"
python experiments.py --n_questions "$N" --mode debate --agents 1 --rounds 4 \
    --out "$OUT/debate_a1_r4.json"

kill $SERVER_PID
echo "Done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
