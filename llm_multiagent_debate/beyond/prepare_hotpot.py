"""Downloads the HotpotQA dev set (distractor setting) once, on the login node.

  source ~/debate_project/venv_vllm/bin/activate
  python prepare_hotpot.py
Keeps, for every question, its two gold paragraphs (A and B): the ones that
contain the supporting facts. Writes data/hotpot_dev.jsonl.
"""
import json
import os

from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
out = os.path.join(HERE, "data", "hotpot_dev.jsonl")
kept = 0
with open(out, "w") as f:
    for r in ds:
        gold = list(dict.fromkeys(r["supporting_facts"]["title"]))   # unique, in order
        if len(gold) != 2:
            continue
        paras = {t: " ".join(s).strip() for t, s in zip(r["context"]["title"], r["context"]["sentences"])}
        if not all(t in paras for t in gold):
            continue
        f.write(json.dumps({"id": r["id"], "question": r["question"], "answer": r["answer"],
                            "type": r["type"],
                            "para_a": {"title": gold[0], "text": paras[gold[0]]},
                            "para_b": {"title": gold[1], "text": paras[gold[1]]}}) + "\n")
        kept += 1
print(f"Wrote {kept} questions to {out}")
