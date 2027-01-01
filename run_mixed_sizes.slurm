#!/bin/bash
# Strong + weak agents: Qwen2.5-7B and Qwen2.5-1.5B debating together, served
# side by side on one GPU (tests "Talk Isn't Always Cheap": does the weak model
# drag the strong one down, or does the strong one lift the weak one?).
# Compare with runs/Qwen2.5-7B-Instruct and runs/Qwen2.5-1.5B-Instruct (debate_a3_r4).
# Submit with:   sbatch run_mixed_sizes.slurm
#SBATCH --job-name=mixed-size
#SBATCH --time=16:00:00
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out

N=${N:-500}
WORK=${WORK:-$HOME/debate_project}
OUT="runs/mixed_sizes"
cd "$WORK"
module load python/3.11.13
# Some GPU nodes lack libbz2 (needed when vLLM / transformers start);
# setup copies it into $WORK/lib.
export LD_LIBRARY_PATH="${WORK:-$HOME/debate_project}/lib:$LD_LIBRARY_PATH"

# 1. Two servers sharing the GPU: the 7B model (~15 GB of weights) gets most
#    of it. They start one after the other, so each sees the memory left.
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
start_server Qwen/Qwen2.5-7B-Instruct strong $PORT_Q 0.70 16384
start_server Qwen/Qwen2.5-1.5B-Instruct weak $PORT_P 0.20 16384
deactivate
echo "Both servers ready"

# 2. Experiments: 3 agents, 4 rounds. Agent order is fixed, so the per-agent
#    breakdown in analyze_debate.py shows strong and weak agents separately.
S=strong@http://localhost:$PORT_Q/v1
W=weak@http://localhost:$PORT_P/v1
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
run() { python experiments.py --n_questions "$N" --mode debate --agents 3 --rounds 4 "$@"; }
run --mix "$S,$S,$W" --out "$OUT/ssw.json"   # 2 strong + 1 weak
run --mix "$S,$W,$W" --out "$OUT/sww.json"   # 1 strong + 2 weak

kill $PIDS
echo "Done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
