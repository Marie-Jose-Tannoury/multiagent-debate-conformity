#!/bin/bash
# "Stubborn" prompt (paper's claim C5): the 3-agent debate and the conformity
# experiment again, with agents told to keep their answer unless shown a
# clear mistake. Compare with debate_a3_r4.json and conformity.jsonl.
# Submit with:   sbatch run_stubborn.slurm
# Other model:   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-3B-Instruct run_stubborn.slurm
#SBATCH --job-name=stubborn
#SBATCH --time=12:00:00
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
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

# 2. Experiments
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
python experiments.py --n_questions "$N" --mode debate --agents 3 --rounds 4 \
    --prompt stubborn --out "$OUT/debate_a3_r4_stubborn.json"
python conformity.py --n_questions "$N" --prompt stubborn --out "$OUT/conformity_stubborn.jsonl"
python analyze_conformity.py "$OUT/conformity_stubborn.jsonl"

kill $SERVER_PID
echo "Done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
