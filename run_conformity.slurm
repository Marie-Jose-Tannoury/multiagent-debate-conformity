#!/bin/bash
# Controlled conformity experiments (conformity.py) with one model.
# Submit with:   sbatch run_conformity.slurm
# Other model:   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-3B-Instruct run_conformity.slurm
# Training data for the January fine-tuning (GSM8K train questions, kept
# separate from the test questions used everywhere else):
#   sbatch --export=ALL,SPLIT=train,N=2000,MODEL=Qwen/Qwen2.5-3B-Instruct run_conformity.slurm
# Real solutions as peers:  --export=ALL,PEERS=natural_self (or natural_other),MODEL=...
#SBATCH --job-name=conformity
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
N=${N:-500}                      # questions per experiment
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 20000))}   # unique per job: jobs can share a node
export OPENAI_API_BASE="http://localhost:$PORT/v1"
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
OUT="runs/$TAG"
cd "$WORK"
module load python/3.11.13
# Some GPU nodes lack libbz2 (needed when vLLM / transformers start);
# setup copies it into $WORK/lib.
export LD_LIBRARY_PATH="${WORK:-$HOME/debate_project}/lib:$LD_LIBRARY_PATH"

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

echo "Job $SLURM_JOB_ID on $(hostname), port $PORT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
for i in $(seq 1 90); do
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "vLLM server crashed. Last lines of logs/vllm_${SLURM_JOB_ID}.log:"
        tail -n 40 "logs/vllm_${SLURM_JOB_ID}.log"; exit 1
    fi
    if curl -sf "localhost:$PORT/v1/models" > /dev/null; then break; fi
    sleep 10
done
# The server must answer AND be serving the expected model.
if ! curl -sf "localhost:$PORT/v1/models" | grep -q "$MODEL"; then
    echo "Server on port $PORT is not serving $MODEL; see logs/vllm_${SLURM_JOB_ID}.log"
    curl -s "localhost:$PORT/v1/models"; kill $SERVER_PID; exit 1
fi
echo "Server ready with $MODEL"

# 2. Experiments. Each saves its own file, so a crash or timeout midway
#    keeps everything finished before it.
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
SPLIT=${SPLIT:-test}
SUFFIX=$([ "$SPLIT" = test ] && echo "" || echo "_$SPLIT")
FINAL_SAMPLES=${FINAL_SAMPLES:-$([ "$SPLIT" = train ] && echo 4 || echo 1)}
# PEERS=natural_self / natural_other: real solutions as peers (shortcut test),
# from the 1.5B model's own samples or from the other models' samples.
PEERS=${PEERS:-generated}
case "$PEERS" in
  natural_self)  PEER_ARGS="--peer_source natural --peer_files runs/Qwen2.5-1.5B-Instruct/sample_12.json"
                 SUFFIX="${SUFFIX}_natural_self" ;;
  natural_other) PEER_ARGS="--peer_source natural --peer_files runs/Qwen2.5-3B-Instruct/sample_12.json,runs/Qwen2.5-7B-Instruct/sample_12.json,runs/Phi-3.5-mini-instruct/sample_12.json"
                 SUFFIX="${SUFFIX}_natural_other" ;;
  *)             PEER_ARGS="" ;;
esac
python conformity.py --n_questions "$N" --final_samples "$FINAL_SAMPLES" $PEER_ARGS \
    --data "../../grade-school-math/grade_school_math/data/$SPLIT.jsonl" \
    --out "$OUT/conformity$SUFFIX.jsonl"
python analyze_conformity.py "$OUT/conformity$SUFFIX.jsonl"

kill $SERVER_PID
echo "Done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
