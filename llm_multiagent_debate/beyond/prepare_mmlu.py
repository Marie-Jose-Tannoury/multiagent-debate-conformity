"""Downloads the MMLU test set (all 57 subjects) once, on the login node.

Run with the training environment (it has the `datasets` package):
  source ~/debate_project/venv_vllm/bin/activate
  python prepare_mmlu.py
Writes data/mmlu_test.jsonl: question, choices (4), answer letter, subject.
"""
import json
import os

from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ds = load_dataset("cais/mmlu", "all", split="test")
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
out = os.path.join(HERE, "data", "mmlu_test.jsonl")
with open(out, "w") as f:
    for r in ds:
        f.write(json.dumps({"question": r["question"], "choices": r["choices"],
                            "answer": "ABCD"[r["answer"]], "subject": r["subject"]}) + "\n")
print(f"Wrote {len(ds)} questions to {out}")
