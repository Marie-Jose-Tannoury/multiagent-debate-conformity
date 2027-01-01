#!/bin/bash
# Mixed-model debate (paper's claim C6): Qwen2.5-3B and Phi-3.5-mini served
# side by side on one GPU, debating alone and together.
# Submit with:   sbatch run_mixed.slurm
#SBATCH --job-name=mixed
#SBATCH --time=16:00:00
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out

N=${N:-500}
WORK=${WORK:-$HOME/debate_project}
OUT="runs/mixed"
cd "$WORK"
module load python/3.11.13
# Some GPU nodes lack libbz2 (needed when vLLM / transformers start);
# setup copies it into $WORK/lib.
export LD_LIBRARY_PATH="${WORK:-$HOME/debate_project}/lib:$LD_LIBRARY_PATH"

# 1. Two servers sharing the GPU. Phi-3.5-mini needs more memory for long
#    conversations (no grouped-query attention), so it gets the larger share.
#    They start one after the other, so each sees the memory the other left.
source venv_vllm/bin/activate
start_server() {  # model, name, port, memory share, max context
    vllm serve "$1" --served-model-name "$2" --port "$3" \
        --gpu-memory-utilization "$4" --max-model-len "$5" \
        > "logs/vllm_${SLURM_JOB_ID}_$2.log" 2>&1 &
    local pid=$!
    PIDS="$PIDS $pid"
    for i in $(seq 1 90); do
        if ! kill -0 $pid 2>/dev/null; then
            echo "Server $2 crashed:"; tail -n 40 "logs/vllm_${SLURM_JOB_ID}_$2.log"
            kill $PIDS 2>/dev/null; exit 1
        fi
        if curl -sf "localhost:$3/v1/models" | grep -q "$1"; then return 0; fi
        sleep 10
    done
    echo "Server $2 did not start; see logs/vllm_${SLURM_JOB_ID}_$2.log"
    kill $PIDS; exit 1
}
# Unique ports per job, since jobs can share a node
PORT_Q=$((20000 + (SLURM_JOB_ID % 10000) * 2))
PORT_P=$((PORT_Q + 1))
echo "Job $SLURM_JOB_ID on $(hostname), ports $PORT_Q / $PORT_P"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
start_server Qwen/Qwen2.5-3B-Instruct qwen $PORT_Q 0.35 16384
start_server microsoft/Phi-3.5-mini-instruct phi $PORT_P 0.55 12288
deactivate
echo "Both servers ready"

# 2. Experiments: 3 agents, 4 rounds; each agent is served by the model named
Q=qwen@http://localhost:$PORT_Q/v1
P=phi@http://localhost:$PORT_P/v1
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
run() { python experiments.py --n_questions "$N" --mode debate --agents 3 --rounds 4 "$@"; }
run --mix "$Q,$Q,$Q" --out "$OUT/qqq.json"   # Qwen alone
run --mix "$P,$P,$P" --out "$OUT/ppp.json"   # Phi alone
run --mix "$Q,$Q,$P" --out "$OUT/qqp.json"   # mostly Qwen
run --mix "$Q,$P,$P" --out "$OUT/qpp.json"   # mostly Phi

kill $PIDS
echo "Done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
