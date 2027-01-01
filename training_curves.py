"""Extracts the training curves of every DPO / SFT run from the job logs.

Run from ~/debate_project (any environment with Python 3):
  python training_curves.py
Writes analysis/curves_<job>.csv (one row per logged step: train loss,
reward accuracy, reward margin; eval rows marked split=eval) and
analysis/curves_index.txt (rows per job, and the size of each preference
dataset by kind: hold / accept).
"""
import ast
import csv
import glob
import json
import os
import re

OUT = "analysis"
os.makedirs(OUT, exist_ok=True)
KEYS = ["loss", "eval_loss", "rewards/accuracies", "eval_rewards/accuracies",
        "rewards/margins", "eval_rewards/margins", "learning_rate", "epoch",
        "mean_token_accuracy", "eval_mean_token_accuracy"]
index = []

for log in sorted(glob.glob("logs/train-dpo_*.out") + glob.glob("logs/train-sft_*.out")):
    text = open(log, errors="ignore").read()
    job = os.path.basename(log)[:-4]
    rows, seen = [], set()
    for m in re.finditer(r"\{'(?:loss|eval_loss)'[^{}]*\}", text):
        try:
            d = ast.literal_eval(m.group())
        except Exception:
            continue
        d = {k: float(v) for k, v in d.items() if k in KEYS}
        d["split"] = "eval" if "eval_loss" in d else "train"
        key = (d["split"], d.get("epoch"))     # the logs print some dicts twice
        if key not in seen:
            seen.add(key)
            rows.append(d)
    if not rows:
        continue
    with open(f"{OUT}/curves_{job}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split"] + KEYS)
        w.writeheader()
        w.writerows(rows)
    n_eval = sum(r["split"] == "eval" for r in rows)
    index.append(f"{job}: {len(rows)} logged rows ({n_eval} eval)")

for train in sorted(glob.glob("llm_multiagent_debate/gsm/runs/*/dpo*/train.jsonl")):
    kinds = {}
    n = 0
    for line in open(train):
        n += 1
        k = json.loads(line).get("kind", "?")
        kinds[k] = kinds.get(k, 0) + 1
    index.append(f"{train}: {n} pairs {kinds}")

open(f"{OUT}/curves_index.txt", "w").write("\n".join(index) + "\n")
print("\n".join(index))
