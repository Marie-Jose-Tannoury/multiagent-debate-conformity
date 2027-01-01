"""Real cost of each method in tokens, not just in model calls.

A debate call reads the question plus every earlier message of the
conversation, including the other agents' full solutions, so it is much
longer than an independent sample. Counts, per question:
  input tokens  = everything the model reads at each call,
  output tokens = everything it writes.

Run from llm_multiagent_debate/gsm with the training environment (it has
`transformers`; the tokenizer is already in the Hugging Face cache):
  source ~/debate_project/venv_vllm/bin/activate
  python token_cost.py
"""
import json
import os

import numpy as np
from transformers import AutoTokenizer

RUNS = "runs"
PER_MESSAGE = 4    # chat-template tokens around each message (role markers)
FILES = ["debate_a3_r4.json", "sample_12.json", "debate_a1_r4.json"]
NAMES = {"debate_a3_r4.json": "Debate, 3 agents x 4 rounds",
         "sample_12.json": "Vote of 12 independent answers",
         "debate_a1_r4.json": "Self-reflection, 1 agent x 4 rounds"}
TOKENIZERS = {}


def tokenizer_for(folder):
    name = "microsoft/Phi-3.5-mini-instruct" if folder.startswith("Phi") else \
        "Qwen/" + folder.split("-Instruct")[0] + "-Instruct"
    if name not in TOKENIZERS:
        TOKENIZERS[name] = AutoTokenizer.from_pretrained(name)
    return TOKENIZERS[name]


def cost(path, tok):
    data = json.load(open(path))
    calls, inputs, outputs = [], [], []
    for contexts, _ in data.values():
        c = i = o = 0
        for ctx in contexts:
            lengths = [len(tok(m["content"])["input_ids"]) + PER_MESSAGE for m in ctx]
            for j, m in enumerate(ctx):
                if m["role"] == "assistant":
                    c += 1
                    i += sum(lengths[:j])     # the model reads everything before its reply
                    o += lengths[j]
        calls.append(c); inputs.append(i); outputs.append(o)
    return np.mean(calls), np.mean(inputs), np.mean(outputs)


def main():
    print("Average per question. total = input + output tokens.\n")
    for folder in sorted(os.listdir(RUNS)):
        paths = [os.path.join(RUNS, folder, f) for f in FILES]
        if not any(os.path.exists(p) for p in paths):
            continue
        tok = tokenizer_for(folder)
        print(f"== {folder}")
        base = None
        for f, p in zip(FILES, paths):
            if not os.path.exists(p):
                continue
            c, i, o = cost(p, tok)
            if f == "sample_12.json":
                base = i + o
            print(f"  {NAMES[f]:<38} calls {c:5.1f}   input {i:8.0f}   output {o:7.0f}   total {i + o:8.0f}")
        dp = os.path.join(RUNS, folder, "debate_a3_r4.json")
        if base and os.path.exists(dp):
            c, i, o = cost(dp, tok)
            print(f"  -> debate costs {(i + o) / base:.1f}x the tokens of the 12-answer vote")
        print()


if __name__ == "__main__":
    main()
