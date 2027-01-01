"""Training data for the learned judge: read 12 solutions, name the correct answer.

  python build_judge_data.py runs/Qwen2.5-1.5B-Instruct/train_debate_a3_r4.json --out runs/Qwen2.5-1.5B-Instruct/judge

From debates on GSM8K TRAINING questions: the 12 answers of a debate (3 agents x
4 rounds) are the candidate solutions, shown in random order. Target: the correct
answer (ground truth of the training question). Only questions where at least
one candidate is correct are used, since the judge chooses among candidates.
The interesting cases are those where the majority is WRONG; they are kept
twice (--hard_weight) so the judge does not just learn to copy the majority.
"""
import argparse
import json
import os
import random

from analyze_debate import extract_answer, ground_truth, is_correct, majority
from judge_common import answer_target, candidates_from, judge_prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("debates", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--hard_weight", type=int, default=2)
    p.add_argument("--eval_frac", type=float, default=0.05)
    args = p.parse_args()
    rng = random.Random(0)

    items, n_hard, n_skip = [], 0, 0
    for path in args.debates:
        for q, (contexts, answer_text) in json.load(open(path)).items():
            gold = ground_truth(answer_text)
            sols = candidates_from(contexts, "debate")
            answers = [extract_answer(s) for s in sols]
            if not any(is_correct(a, gold) for a in answers):
                n_skip += 1
                continue
            hard = not is_correct(majority(answers), gold)
            n_hard += hard
            for _ in range(args.hard_weight if hard else 1):
                items.append({"prompt": judge_prompt(q, sols, rng),
                              "chosen": [{"role": "assistant", "content": answer_target(gold)}]})
    rng.shuffle(items)
    n_eval = max(1, int(len(items) * args.eval_frac))
    os.makedirs(args.out, exist_ok=True)
    for split, part in [("eval", items[:n_eval]), ("train", items[n_eval:])]:
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as f:
            for it in part:
                f.write(json.dumps(it) + "\n")
    print(f"judge: {len(items) - n_eval} train / {n_eval} eval examples; {n_hard} questions where the "
          f"majority is wrong (x{args.hard_weight}); {n_skip} skipped (no correct candidate)")


if __name__ == "__main__":
    main()
