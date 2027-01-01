#!/bin/bash
# Does the network know who is right when a peer disagrees? (CPU, no GPU needed)
#   sbatch run_probe_right_cpu.slurm
#SBATCH --job-name=proberight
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
# 1. Base 1.5B, real peers (the model's own earlier solutions)
python probe_who_is_right.py --model $Q15 --data runs/Qwen2.5-1.5B-Instruct/conformity_natural_self.jsonl \
    --name right_base_real
# 2. DPO 1.5B, real peers: did fine-tuning change what the network knows?
python probe_who_is_right.py --model $Q15 --adapter "$WORK/adapters/Qwen2.5-1.5B-Instruct-dpo" \
    --data runs/Qwen2.5-1.5B-Instruct-dpo/conformity_natural_self.jsonl --name right_dpo_real
echo "Done."
