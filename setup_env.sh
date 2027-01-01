#!/bin/bash
# One-time setup (run on the login node, from the repository root).
# The paper's code is already in llm_multiagent_debate/ (with the changes listed
# in the README); it is only downloaded if missing. Creates:
#   venv_vllm    vLLM, transformers, TRL, PEFT (serving, training, probes)
#   venv_debate  openai==0.27.6 client used by the paper's code
set -e
module load python/3.11.13 2>/dev/null || true
WORK=${WORK:-$HOME/debate_project}
mkdir -p "$WORK/logs" && cd "$WORK"
if [ ! -f llm_multiagent_debate/gsm/gen_gsm.py ]; then
    git clone https://github.com/composable-models/llm_multiagent_debate.git /tmp/paper_code_$$
    cp -rn /tmp/paper_code_$$/. llm_multiagent_debate/
    rm -rf /tmp/paper_code_$$
fi
[ -d grade-school-math ] || git clone https://github.com/openai/grade-school-math.git
python -m venv venv_vllm
source venv_vllm/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir vllm trl peft datasets scikit-learn
deactivate
python -m venv venv_debate
source venv_debate/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir openai==0.27.6 numpy pandas tqdm scipy
deactivate
echo "Setup done in $WORK"
