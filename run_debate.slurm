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
PORT=${PORT:-8000}
WORK=${WORK:-$HOME/debate_project}
cd "$WORK"
module load python/3.11.13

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
for i in $(seq 1 90); do
    if curl -s "localhost:$PORT/v1/models" > /dev/null; then break; fi
    sleep 10
done
if ! curl -s "localhost:$PORT/v1/models" > /dev/null; then
    echo "vLLM server did not start; see logs/vllm_${SLURM_JOB_ID}.log"
    kill $SERVER_PID; exit 1
fi
echo "Server ready with $MODEL"

# 3. Run the paper's code unchanged except for the edits listed in the README.
source venv_debate/bin/activate
cd llm_multiagent_debate/gsm
python gen_gsm.py
python eval_gsm.py

kill $SERVER_PID
