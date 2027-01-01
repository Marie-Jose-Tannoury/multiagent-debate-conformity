#!/bin/bash
# Linear probes on hidden states: is conformity predictable inside the network?
#   sbatch run_probe.slurm
# No vLLM server: plain PyTorch forward passes (venv_vllm has torch, transformers, peft).
#SBATCH --job-name=probe7b
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

WORK=${WORK:-$HOME/debate_project}
cd "$WORK"
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"
source venv_vllm/bin/activate
cd llm_multiagent_debate/gsm
echo "Job $SLURM_JOB_ID on $(hostname)"

# 4. Base 7B, fabricated peers: does it hold at a larger scale?
python probe_conformity.py --model Qwen/Qwen2.5-7B-Instruct --data runs/Qwen2.5-7B-Instruct/conformity.jsonl --max_rows 1500 --layer_step 2 --name qwen7b_base_fake
echo "Done."
