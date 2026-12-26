#!/bin/bash
# One-time setup for the multi-agent debate project.
# Run on a LOGIN node (it needs internet access).
# Home quota is 100 GB, so pip runs with --no-cache-dir to avoid
# filling ~/.cache/pip with several GB of wheels.
set -e
module load python/3.11.13

WORK=${WORK:-$HOME/debate_project}
mkdir -p "$WORK/logs" && cd "$WORK"

# 1. The paper's official code and the GSM8K dataset
git clone https://github.com/composable-models/llm_multiagent_debate.git
git clone https://github.com/openai/grade-school-math.git

# 2. Environment for the model server (vLLM)
python -m venv venv_vllm
source venv_vllm/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir vllm
deactivate

# 3. Environment for the paper's code.
#    It was written for openai==0.27.6 (old API), which conflicts with vLLM,
#    hence the separate environment. The repo's pinned numpy/pandas versions
#    don't install on recent Python, so we only pin openai.
python -m venv venv_debate
source venv_debate/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir openai==0.27.6 numpy pandas tqdm
deactivate

# 4. Download the model weights now, so the GPU job doesn't wait on it.
#    About 15 GB per 7-8B model: with ~50 GB free, keep to 2 models at a time.
source venv_vllm/bin/activate
huggingface-cli download Qwen/Qwen2.5-7B-Instruct   # newer versions: `hf download ...`
deactivate

echo "Setup done in $WORK"
