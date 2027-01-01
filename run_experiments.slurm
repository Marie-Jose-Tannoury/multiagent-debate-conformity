#!/bin/bash
# Runs a batch of debate experiments with one model, loading it only once.
# Submit with:   sbatch run_experiments.slurm
# Other model:   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-3B-Instruct run_experiments.slurm
# GSM-Hard:      sbatch --export=ALL,DATASET=gsm_hard run_experiments.slurm
#SBATCH --job-name=debate-exp
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
N=${N:-500}                      # questions per experiment
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 20000))}   # unique per job: jobs can share a node
export OPENAI_API_BASE="http://localhost:$PORT/v1"
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
DATASET=${DATASET:-gsm8k}          # gsm8k, or gsm_hard (run prepare_gsm_hard.py first)
if [ "$DATASET" = gsm_hard ]; then
    DATA_ARG="--data ../../gsm_hard/test.jsonl"; OUT="runs/$TAG-gsmhard"
else
    DATA_ARG=""; OUT="runs/$TAG"
fi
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
run() { python experiments.py --n_questions "$N" $DATA_ARG "$@"; }

# Main setting, extended to 4 rounds (rounds 1-2 reproduce the paper;
# rounds 3-4 test "more rounds help")
run --mode debate --agents 3 --rounds 4 --out "$OUT/debate_a3_r4.json"
# Reflection / self-correction control: one agent revising its own answer
run --mode debate --agents 1 --rounds 4 --out "$OUT/debate_a1_r4.json"
# Compute-matched voting: 12 independent answers = as many generations as
# 3 agents x 4 rounds, so voting and debate can be compared at equal cost
run --mode sample --agents 12 --out "$OUT/sample_12.json"
# Number of agents (paper: "more agents help")
run --mode debate --agents 2 --rounds 3 --out "$OUT/debate_a2_r3.json"
run --mode debate --agents 4 --rounds 3 --out "$OUT/debate_a4_r3.json"
run --mode debate --agents 5 --rounds 3 --out "$OUT/debate_a5_r3.json"

kill $SERVER_PID
echo "All experiments done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
