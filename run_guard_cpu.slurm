#!/bin/bash
# Can the network's own state stop it from conforming? (CPU, no GPU needed)
#   sbatch run_guard_cpu.slurm
#SBATCH --job-name=guard
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out

WORK=${WORK:-$HOME/debate_project}
cd "$WORK"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"
source venv_vllm/bin/activate
cd llm_multiagent_debate/gsm
echo "Job $SLURM_JOB_ID on $(hostname)"

Q15=Qwen/Qwen2.5-1.5B-Instruct
# 1. Base 1.5B, real peers
python probe_guard.py --model $Q15 --data runs/Qwen2.5-1.5B-Instruct/conformity_natural_self.jsonl \
    --samples runs/Qwen2.5-1.5B-Instruct/sample_12.json --name guard_base
# 2. DPO 1.5B, real peers: does the guard add anything on top of fine-tuning?
python probe_guard.py --model $Q15 --adapter "$WORK/adapters/Qwen2.5-1.5B-Instruct-dpo" \
    --data runs/Qwen2.5-1.5B-Instruct-dpo/conformity_natural_self.jsonl \
    --samples runs/Qwen2.5-1.5B-Instruct-dpo/sample_12.json --name guard_dpo
echo "Done."
