"""Learned judge vs. majority vote, on the same 12 candidate answers.

  python judge_eval.py --model judge runs/Qwen2.5-1.5B-Instruct/debate_a3_r4.json runs/Qwen2.5-1.5B-Instruct/sample_12.json
(needs the vLLM server serving the judge adapter under the name given by --model)

For every file (debate: 12 answers = 3 agents x 4 rounds; samples: 12
independent answers) and every question: the judge reads the 12 solutions and
names an answer. Compared on the same questions with the majority of the same
12 answers, with an exact McNemar test. Also: oracle = at least one correct.
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from math import comb

import numpy as np
import openai

from analyze_debate import extract_answer, ground_truth, is_correct, majority
from judge_common import candidates_from, judge_answer, judge_prompt

openai.api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
openai.api_key = "EMPTY"


def ask(messages, model):
    for _ in range(3):
        try:
            r = openai.ChatCompletion.create(model=model, messages=messages, temperature=0.0, max_tokens=40)
            return r["choices"][0]["message"]["content"]
        except Exception as e:   # retry, then count as no answer
            err = str(e)
    return f"[API ERROR] {err}"


def mcnemar(a, b):
    oa, ob = int((a & ~b).sum()), int((~a & b).sum())
    n, k = oa + ob, min(oa, ob)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return oa, ob, p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--model", default="judge")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    for path in args.files:
        if not os.path.exists(path):
            print(f"\n=== {path}: not found, skipped")
            continue
        data = json.load(open(path))
        rng = random.Random(1)
        rows = []
        for q, (contexts, answer_text) in data.items():
            sols = candidates_from(contexts, "any")
            rows.append((q, sols, ground_truth(answer_text), judge_prompt(q, sols, rng)))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            replies = list(pool.map(lambda r: ask(r[3], args.model), rows))
        judge_ok, maj_ok, oracle, hard_fixed, hard = [], [], [], 0, 0
        for (q, sols, gold, _), rep in zip(rows, replies):
            answers = [extract_answer(s) for s in sols]
            j, m = judge_answer(rep), majority(answers)
            judge_ok.append(is_correct(j, gold))
            maj_ok.append(is_correct(m, gold))
            oracle.append(any(is_correct(a, gold) for a in answers))
            if oracle[-1] and not maj_ok[-1]:
                hard += 1
                hard_fixed += judge_ok[-1]
        J, M = np.array(judge_ok), np.array(maj_ok)
        oa, ob, pv = mcnemar(J, M)
        print(f"\n=== {path}  ({len(rows)} questions, {len(rows[0][1]) if rows else 0} candidates each)")
        print(f"  majority of the candidates   {100 * M.mean():5.1f}")
        print(f"  learned judge                {100 * J.mean():5.1f}   (judge - majority {100 * (J.mean() - M.mean()):+.1f}, "
              f"only judge {oa} / only majority {ob}, McNemar p = {pv:.3g})")
        print(f"  oracle (one candidate right) {100 * np.mean(oracle):5.1f}")
        print(f"  majority wrong but a candidate right: {hard} questions, judge fixes {hard_fixed}")
        print(f"  judge answers it could not read: {sum(judge_answer(r) is None for r in replies)}")


if __name__ == "__main__":
    main()
