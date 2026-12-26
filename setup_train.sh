#!/bin/bash
# Adds the training libraries (TRL, PEFT) to the existing vLLM environment,
# without changing its torch / transformers versions (saves ~5 GB of disk
# compared with a separate environment). Run once on the login node.
set -e
cd "$HOME/debate_project"
module load python/3.11.13
source venv_vllm/bin/activate
pip freeze | grep -iE "^(torch|transformers)==" > /tmp/keep_versions.txt
cat /tmp/keep_versions.txt
pip install --no-cache-dir -c /tmp/keep_versions.txt trl peft datasets accelerate
python -c "import trl, peft, transformers, torch; print('trl', trl.__version__, '| peft', peft.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__)"
python -c "import vllm; print('vllm still imports:', vllm.__version__)"
