#!/bin/bash
# Evaluates a fine-tuned model (base model + LoRA adapter) on the TEST
# questions with the same experiments as the base model.
#   sbatch --dependency=afterok:<jobid of train-dpo> run_eval_dpo.slurm
# Other adapter / subset:  --export=ALL,MODEL=...,VARIANT=sft,EXPS=sample+natural
#SBATCH --job-name=eval-dpo
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out

MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
N=${N:-500}
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 20000))}   # unique per job: jobs can share a node
export OPENAI_API_BASE="http://localhost:$PORT/v1"
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
VARIANT=${VARIANT:-dpo}        # dpo, sft, dpo_accept2: which adapter to evaluate
ADAPTER="$WORK/adapters/$TAG-$VARIANT"
OUT="runs/$TAG-$VARIANT"
# Which experiments to run (all by default):
#   conformity  debate  sample (12 independent answers)  natural (real-solution peers)
EXPS=${EXPS:-"conformity debate sample natural"}
cd "$WORK"
module load python/3.11.13
# Some GPU nodes lack libbz2 (needed when vLLM / transformers start);
# setup copies it into $WORK/lib.
export LD_LIBRARY_PATH="${WORK:-$HOME/debate_project}/lib:$LD_LIBRARY_PATH"
if [ ! -d "$ADAPTER" ]; then echo "Adapter not found: $ADAPTER"; exit 1; fi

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

# 2. Experiments (same as for the base model)
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
EXPS="${EXPS//+/ }"   # "sample+natural" also works (handy with sbatch --export)
has() { case " $EXPS " in *" $1 "*) return 0 ;; esac; return 1; }
if has conformity; then
    python conformity.py --n_questions "$N" --out "$OUT/conformity.jsonl"
    python analyze_conformity.py "$OUT/conformity.jsonl"
fi
if has debate; then
    python experiments.py --n_questions "$N" --mode debate --agents 3 --rounds 4 \
        --out "$OUT/debate_a3_r4.json"
    python experiments.py --n_questions "$N" --mode debate --agents 1 --rounds 4 \
        --out "$OUT/debate_a1_r4.json"
fi
if has sample; then   # fair voting baseline for the fine-tuned model
    python experiments.py --n_questions "$N" --mode sample --agents 12 \
        --out "$OUT/sample_12.json"
fi
if has natural; then  # shortcut test: real solutions as peers instead of generated ones
    python conformity.py --n_questions "$N" --peer_source natural \
        --peer_files runs/Qwen2.5-1.5B-Instruct/sample_12.json \
        --out "$OUT/conformity_natural_self.jsonl"
    python conformity.py --n_questions "$N" --peer_source natural \
        --peer_files runs/Qwen2.5-3B-Instruct/sample_12.json,runs/Qwen2.5-7B-Instruct/sample_12.json,runs/Phi-3.5-mini-instruct/sample_12.json \
        --out "$OUT/conformity_natural_other.jsonl"
fi

kill $SERVER_PID
echo "Done; results in $WORK/llm_multiagent_debate/gsm/$OUT"
