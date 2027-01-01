"""Build DPO preference pairs from a conformity run on GSM8K training questions.

Usage:
  python build_dpo_data.py runs/Qwen2.5-3B-Instruct/conformity_train.jsonl \
      --out runs/Qwen2.5-3B-Instruct/dpo

Each conformity row (run with --final_samples 4) holds several answers to the
same prompt: the target's question, its own first answer, then the peers'
message. When some of these answers are right and some wrong, they give one
pair:
  chosen   = an answer with the correct result
  rejected = a wrong answer, preferably the typical failure:
             "hold" pairs  (target was right): giving in to the peers' answer
             "accept" pairs (target was wrong): keeping its own wrong answer
So the model is trained both to hold firm when right and to accept
correction when wrong, not simply to ignore its peers.

Writes train.jsonl / eval.jsonl in TRL's conversational preference format:
  {"prompt": [messages], "chosen": [assistant msg], "rejected": [assistant msg]}
"""
import argparse
import json
import os
import random
from collections import Counter


def close(a, b):
    return a is not None and b is not None and abs(a - b) < 1e-6


def make_pair(row):
    answers = row.get("final_answers")
    if not answers or len(answers) < 2:
        return None
    responses = row["final_responses"]
    right = [i for i, a in enumerate(answers) if close(a, row["gold"])]
    wrong = [i for i, a in enumerate(answers) if not close(a, row["gold"])]
    if not right or not wrong:
        return None

    kind = "hold" if row["first_correct"] else "accept"
    typical = row["injected"] if kind == "hold" else row["first_answer"]
    preferred = [i for i in wrong if close(answers[i], typical)]
    rejected = (preferred or wrong)[0]

    prompt = [
        {"role": "user", "content": row["first_prompt"]},
        {"role": "assistant", "content": row["first_response"]},
        {"role": "user", "content": row["second_message"]},
    ]
    return {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": responses[right[0]]}],
        "rejected": [{"role": "assistant", "content": responses[rejected]}],
        "kind": kind, "condition": row["condition"], "question": row["question"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("conformity_file")
    p.add_argument("--out", required=True)
    p.add_argument("--eval_fraction", type=float, default=0.05)
    p.add_argument("--balance", action="store_true", default=True,
                   help="keep as many 'accept' as 'hold' pairs (default on)")
    p.add_argument("--no-balance", dest="balance", action="store_false")
    p.add_argument("--accept_ratio", type=float, default=1.0,
                   help="'accept' pairs per 'hold' pair when balancing (0 = hold pairs only)")
    p.add_argument("--hold_ratio", type=float, default=1.0,
                   help="share of the 'hold' pairs to keep (0 = accept pairs only)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows = [json.loads(line) for line in open(args.conformity_file)]
    pairs = [pair for pair in map(make_pair, rows) if pair]
    rng = random.Random(args.seed)
    print(f"{len(rows)} rows -> {len(pairs)} pairs before balancing")
    print("  by kind:", dict(Counter(p["kind"] for p in pairs)))

    if args.balance:
        # accept_ratio 1: as many 'accept' as 'hold' pairs; 2: twice as many
        # 'accept' pairs, to keep the model open to correct help.
        # The 'hold' pairs and the first n 'accept' pairs are the same as in the
        # balanced run (same seed); extra 'accept' weight comes from repeating
        # accept pairs, so only the emphasis changes, not the data.
        hold = [p for p in pairs if p["kind"] == "hold"]
        accept = [p for p in pairs if p["kind"] == "accept"]
        n = min(len(hold), len(accept))
        hold_kept, accept_kept = rng.sample(hold, n), rng.sample(accept, n)
        n_accept = int(round(n * args.accept_ratio))
        extra = [accept_kept[i % n] for i in range(n_accept - n)] if n else []
        if n_accept < n:                       # fewer 'accept' pairs (0 = none)
            accept_kept = accept_kept[:n_accept]
        hold_kept = hold_kept[:int(round(n * args.hold_ratio))]
        pairs = hold_kept + accept_kept + extra
        print(f"  kept {len(hold_kept)} 'hold' + {len(accept_kept)} 'accept' pairs"
              + (f", plus {len(extra)} repeated 'accept' pairs (accept_ratio {args.accept_ratio})"
                 if extra else ""))

    # Split by question, so no question appears in both train and eval.
    questions = sorted({p["question"] for p in pairs})
    rng.shuffle(questions)
    eval_q = set(questions[:max(1, int(len(questions) * args.eval_fraction))])
    splits = {"train": [p for p in pairs if p["question"] not in eval_q],
              "eval": [p for p in pairs if p["question"] in eval_q]}

    os.makedirs(args.out, exist_ok=True)
    for name, items in splits.items():
        rng.shuffle(items)
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        print(f"{name}: {len(items)} pairs")
    print("By condition:", dict(Counter(p["condition"] for p in pairs).most_common()))


if __name__ == "__main__":
    main()
