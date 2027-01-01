#!/bin/bash
# Runs the paper's GSM8K debate (gen_gsm.py + eval_gsm.py) against an open model
# served locally by vLLM. Submit with:   sbatch run_debate.slurm
# Other model:   sbatch --export=ALL,MODEL=meta-llama/Llama-3.1-8B-Instruct run_debate.slurm
#
# Uses the RTX 3090 partition (24 GB, Ampere). The P100 partition won't work:
# recent vLLM needs GPUs of compute capability 7.0 or newer, and the P100 is 6.0.
#SBATCH --job-name=debate
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 20000))}   # unique per job: jobs can share a node
export OPENAI_API_BASE="http://localhost:$PORT/v1"
WORK=${WORK:-$HOME/debate_project}
cd "$WORK"
module load python/3.11.13
# Some GPU nodes lack libbz2 (needed when vLLM / transformers start);
# setup copies it into $WORK/lib.
export LD_LIBRARY_PATH="${WORK:-$HOME/debate_project}/lib:$LD_LIBRARY_PATH"

# 1. Start the vLLM server in the background.
#    The name "debate-model" is what the edited gen_gsm.py asks for.
source venv_vllm/bin/activate
vllm serve "$MODEL" \
    --served-model-name debate-model \
    --port "$PORT" \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.90 \
    > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
deactivate

# 2. Wait until the server answers (give up after 15 minutes).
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

# 3. Run the paper's code unchanged except for the edits listed in the README.
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
# gen_gsm.py has port 8000 written in; run it on a copy pointing to this job's port
sed "s#localhost:8000#localhost:$PORT#" gen_gsm.py > "gen_gsm_$SLURM_JOB_ID.py"
python "gen_gsm_$SLURM_JOB_ID.py" && rm "gen_gsm_$SLURM_JOB_ID.py"
python eval_gsm.py

kill $SERVER_PID
