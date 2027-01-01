#!/bin/bash
# Linear probes on hidden states: is conformity predictable inside the network?
#   sbatch run_probe.slurm
# No vLLM server: plain PyTorch forward passes (venv_vllm has torch, transformers, peft).
#SBATCH --job-name=probe15
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out

WORK=${WORK:-$HOME/debate_project}
cd "$WORK"
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"
source venv_vllm/bin/activate
cd llm_multiagent_debate/gsm
echo "Job $SLURM_JOB_ID on $(hostname)"

Q15=Qwen/Qwen2.5-1.5B-Instruct
# 1. Base 1.5B, fabricated peers
python probe_conformity.py --model $Q15 --data runs/Qwen2.5-1.5B-Instruct/conformity.jsonl --max_rows 1500 --layer_step 2 --name qwen1.5b_base_fake
# 2. Base 1.5B, real peers (the model's own earlier wrong solutions)
python probe_conformity.py --model $Q15 --data runs/Qwen2.5-1.5B-Instruct/conformity_natural_self.jsonl --max_rows 1500 --layer_step 2 --name qwen1.5b_base_real
# 3. DPO 1.5B, real peers: what did fine-tuning change inside?
python probe_conformity.py --model $Q15 --adapter "$WORK/adapters/Qwen2.5-1.5B-Instruct-dpo" \
    --data runs/Qwen2.5-1.5B-Instruct-dpo/conformity_natural_self.jsonl --max_rows 1500 --layer_step 2 --name qwen1.5b_dpo_real
echo "Done."
