"""Prints answers the evaluation could not read, to fix the answer parser.

  cd ~/debate_project/llm_multiagent_debate/beyond
  python show_unparsed.py > ~/debate_project/analysis/unparsed_examples.txt
"""
import json
import random
import evaluate_beyond as E

RUNS = [("mmlu", "runs/Qwen2.5-1.5B-Instruct-mmlu/debate_a3_r4.json"),
        ("mmlu", "runs/Qwen2.5-7B-Instruct-mmlu/sample_12.json"),
        ("hotpot", "runs/Qwen2.5-3B-Instruct-hotpot/debate_full_a3_r4.json"),
        ("hotpot", "runs/Qwen2.5-7B-Instruct-hotpot/debate_split_a3_r4.json"),
        ("hotpot", "runs/Qwen2.5-1.5B-Instruct-hotpot/sample_full_12.json")]
random.seed(0)
for task, path in RUNS:
    data = json.load(open(path))
    parse = E.parse_choice if task == "mmlu" else E.extract_short
    failed, parsed = [], []
    for key, (contexts, gold) in data.items():
        for ctx in contexts:
            msgs = [m["content"] for m in ctx if m["role"] == "assistant"]
            for r, m in enumerate(msgs):
                (failed if parse(m) is None else parsed).append((r, m, gold))
    print("=" * 100)
    print(f"{path}: {len(failed)} unreadable of {len(failed) + len(parsed)}")
    for r, m, gold in random.sample(failed, min(6, len(failed))):
        print(f"--- round {r + 1}, gold {gold if task == 'mmlu' else gold['answer']!r}, last 300 chars:")
        print(m[-300:].replace("\n", " | "))
    if task == "hotpot":
        print("--- some READ answers vs gold (to check the normalisation):")
        for r, m, gold in random.sample(parsed, min(8, len(parsed))):
            print(f"   round {r + 1}: read {E.extract_short(m)!r}   gold {gold['answer']!r}")
