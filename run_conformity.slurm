#!/bin/bash
# Controlled conformity experiments (conformity.py) with one model.
# Submit with:   sbatch run_conformity.slurm
# Other model:   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-3B-Instruct run_conformity.slurm
# Training data for the January fine-tuning (GSM8K train questions, kept
# separate from the test questions used everywhere else):
#   sbatch --export=ALL,SPLIT=train,N=2000,MODEL=Qwen/Qwen2.5-3B-Instruct run_conformity.slurm
#SBATCH --job-name=conformity
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
N=${N:-500}                      # questions per experiment
PORT=${PORT:-8000}
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
OUT="runs/$TAG"
cd "$WORK"
module load python/3.11.13

# 1. Model server. 16k context: with 5 agents and several rounds, the
#    conversations get long because each agent reads everyone's answers.
source venv_vllm/bin/activate
vllm serve "$MODEL" \
    --served-model-name debate-model \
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
echo "Server ready with $MODEL"

# 2. Experiments. Each saves its own file, so a crash or timeout midway
#    keeps everything finished before it.
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
SPLIT=${SPLIT:-test}
SUFFIX=$([ "$SPLIT" = test ] && echo "" || echo "_$SPLIT")
FINAL_SAMPLES=${FINAL_SAMPLES:-$([ "$SPLIT" = train ] && echo 4 || echo 1)}
python conformity.py --n_questions "$N" --final_samples "$FINAL_SAMPLES" \
    --data "../../grade-school-math/grade_school_math/data/$SPLIT.jsonl" \
    --out "$OUT/conformity$SUFFIX.jsonl"
python analyze_conformity.py "$OUT/conformity$SUFFIX.jsonl"

kill $SERVER_PID
echo "Done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
