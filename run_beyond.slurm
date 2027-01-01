#!/bin/bash
# Debate vs. compute-matched baselines beyond math (MMLU, biographies).
#   MMLU:          sbatch --export=ALL,TASK=mmlu,MODEL=Qwen/Qwen2.5-7B-Instruct run_beyond.slurm
#   Biographies:   sbatch --export=ALL,TASK=bio,MODEL=Qwen/Qwen2.5-7B-Instruct run_beyond.slurm
#                  (with the 7B model the biographies are also judged in the same job)
#   HotpotQA split evidence: sbatch --export=ALL,TASK=hotpot,MODEL=Qwen/Qwen2.5-7B-Instruct run_beyond.slurm
#   500 comparison questions: sbatch --export=ALL,TASK=hotpotcmp,MODEL=Qwen/Qwen2.5-7B-Instruct run_beyond.slurm
#   Judge only:    sbatch --export=ALL,TASK=judge run_beyond.slurm
#                  (serves Qwen 7B and judges every runs/*-bio folder not judged yet)
#SBATCH --job-name=beyond
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

TASK=${TASK:-mmlu}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
[ "$TASK" = judge ] && MODEL=Qwen/Qwen2.5-7B-Instruct
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 20000))}
export OPENAI_API_BASE="http://localhost:$PORT/v1"
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
cd "$WORK"
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"

# 1. Model server (same settings as the GSM8K runs)
source venv_vllm/bin/activate
vllm serve "$MODEL" --served-model-name debate-model --port "$PORT" \
    --max-model-len 16384 --gpu-memory-utilization 0.90 \
    > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
deactivate
echo "Job $SLURM_JOB_ID on $(hostname), port $PORT, task $TASK, model $MODEL"
for i in $(seq 1 90); do
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "vLLM server crashed:"; tail -n 40 "logs/vllm_${SLURM_JOB_ID}.log"; exit 1
    fi
    curl -sf "localhost:$PORT/v1/models" > /dev/null && break
    sleep 10
done
if ! curl -sf "localhost:$PORT/v1/models" | grep -q "$MODEL"; then
    echo "Server on port $PORT is not serving $MODEL"; kill $SERVER_PID; exit 1
fi
echo "Server ready"

# 2. Runs (each saves its own file)
source venv_debate/bin/activate
cd llm_multiagent_debate/beyond
if [ "$TASK" = mmlu ]; then
    OUT="runs/$TAG-mmlu"
    run() { python beyond_math.py --task mmlu --n_questions 500 "$@"; }
    run --mode debate --agents 3 --rounds 4 --out "$OUT/debate_a3_r4.json"
    run --mode sample --agents 12 --out "$OUT/sample_12.json"
    run --mode debate --agents 1 --rounds 4 --out "$OUT/debate_a1_r4.json"
    python evaluate_beyond.py mmlu "$OUT"/*.json
elif [ "$TASK" = bio ]; then
    OUT="runs/$TAG-bio"
    run() { python beyond_math.py --task bio --n_questions 100 "$@"; }
    run --mode debate --agents 3 --rounds 4 --out "$OUT/debate_a3_r4.json"
    run --mode sample --agents 12 --out "$OUT/sample_12.json"
    run --mode usc --samples "$OUT/sample_12.json" --out "$OUT/usc_12.json"
    run --mode debate --agents 1 --rounds 4 --out "$OUT/debate_a1_r4.json"
    if [ "$MODEL" = Qwen/Qwen2.5-7B-Instruct ]; then
        python evaluate_beyond.py bio-judge "$OUT"/*.json
        python evaluate_beyond.py bio "$OUT"/*.json
    else
        echo "Biographies generated; judge them with: sbatch --export=ALL,TASK=judge run_beyond.slurm"
    fi
elif [ "$TASK" = hotpot ]; then
    OUT="runs/$TAG-hotpot"
    run() { python hotpot_split.py --n_questions 500 "$@"; }
    run --mode debate --evidence split --agents 3 --rounds 4 --out "$OUT/debate_split_a3_r4.json"
    run --mode sample --evidence split --agents 12 --out "$OUT/sample_split_12.json"
    run --mode sample --evidence full --agents 12 --out "$OUT/sample_full_12.json"
    run --mode debate --evidence full --agents 3 --rounds 4 --out "$OUT/debate_full_a3_r4.json"
    python evaluate_beyond.py hotpot "$OUT"/*.json
elif [ "$TASK" = hotpotcmp ]; then   # 500 comparison questions, split evidence only
    OUT="runs/$TAG-hotpotcmp"
    run() { python hotpot_split.py --qtype comparison --n_questions 500 --evidence split "$@"; }
    run --mode debate --agents 3 --rounds 4 --out "$OUT/debate_split_a3_r4.json"
    run --mode sample --agents 12 --out "$OUT/sample_split_12.json"
    python evaluate_beyond.py hotpot "$OUT"/*.json
    python hotpot_paired.py "$OUT/debate_split_a3_r4.json" "$OUT/sample_split_12.json"
else   # judge
    python evaluate_beyond.py bio-judge runs/*-bio/*.json
    python evaluate_beyond.py bio runs/*-bio/*.json
fi

kill $SERVER_PID
echo "Done."
