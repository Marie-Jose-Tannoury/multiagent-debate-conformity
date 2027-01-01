#!/bin/bash
# Multiagent Finetuning, step 2: 3 generators + 3 critics (one per agent) and the learned judge.
#SBATCH --job-name=maft-train
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
WORK=${WORK:-$HOME/debate_project}
TAG=$(basename "$MODEL")
cd "$WORK/llm_multiagent_debate/gsm"
module load python/3.11.13
export LD_LIBRARY_PATH="$WORK/lib:$LD_LIBRARY_PATH"
source "$WORK/venv_vllm/bin/activate"
set -e
python build_maft_data.py "runs/$TAG/train_debate_a3_r4.json" --out "runs/$TAG/maft"
python build_judge_data.py "runs/$TAG/train_debate_a3_r4.json" --out "runs/$TAG/judge"
for a in gen_1 gen_2 gen_3 critic_1 critic_2 critic_3; do
    echo "=== training $a"
    python train_sft.py --model "$MODEL" --data "runs/$TAG/maft/$a" --output "$WORK/adapters/$TAG-maft-$a"
done
echo "=== training judge"
python train_sft.py --model "$MODEL" --data "runs/$TAG/judge" --output "$WORK/adapters/$TAG-judge" --max_length 6144
echo "Done."
