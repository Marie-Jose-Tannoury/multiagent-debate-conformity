"""When does debate help? Questions grouped by how the 3 agents answered in round 1.

Usage (no GPU, from llm_multiagent_debate/gsm):
  python analyze_agreement.py runs/*/debate_a3_r4.json
For each debate file with a sample_12.json next to it, the questions are split by
the round-1 answers of the three agents:
  unanimous right     all three give the correct answer
  unanimous wrong     all three give the same wrong answer
  2-1, majority right two agree on the correct answer, one differs
  2-1, minority right two agree on a wrong answer, the third one is correct
  2-1, all wrong      two agree on a wrong answer, the third is also wrong
  all different       three different answers (or unreadable ones)
and in each group we compare, on the same questions: the round-1 vote, the debate
(majority of the last round) and the vote of 12 independent answers.
"""
import json
import os
import sys

import numpy as np

from analyze_debate import extract_answer, ground_truth, is_correct, majority

GROUPS = ["unanimous right", "unanimous wrong", "2-1, majority right",
          "2-1, minority right", "2-1, all wrong", "all different"]


def load_by_question(path):
    data = json.load(open(path))
    out = {}
    for q, (contexts, answer_text) in data.items():
        answers = [[extract_answer(m["content"]) for m in ctx if m["role"] == "assistant"] for ctx in contexts]
        out[q] = (answers, ground_truth(answer_text))
    return out


def group_of(first, gold):
    ok = [is_correct(a, gold) for a in first]
    same = lambda a, b: a is not None and b is not None and is_correct(a, b)
    a, b, c = first
    if same(a, b) and same(b, c):
        return "unanimous right" if ok[0] else "unanimous wrong"
    pairs = [(a, b, c, ok[2]), (a, c, b, ok[1]), (b, c, a, ok[0])]
    for x, y, odd, odd_ok in pairs:
        if same(x, y):
            if is_correct(x, gold):
                return "2-1, majority right"
            return "2-1, minority right" if odd_ok else "2-1, all wrong"
    return "all different"


def main(paths):
    for path in paths:
        sample = os.path.join(os.path.dirname(path), "sample_12.json")
        if not os.path.exists(sample):
            continue
        deb, smp = load_by_question(path), load_by_question(sample)
        qs = [q for q in deb if q in smp]
        rows = {g: [] for g in GROUPS}
        for q in qs:
            answers, gold = deb[q]
            if len(answers) != 3:
                break
            first = [a[0] for a in answers]
            r1 = is_correct(majority(first), gold)
            debate = is_correct(majority([a[-1] for a in answers]), gold)
            vote12 = is_correct(majority([a[0] for a in smp[q][0]]), gold)
            rows[group_of(first, gold)].append((r1, debate, vote12))
        else:
            n = len(qs)
            print(f"\n=== {path}  ({n} questions, compared with {os.path.basename(sample)})")
            print(f"  {'round-1 answers':<22} {'share':>6} {'n':>4}   {'round-1 vote':>12} {'debate':>7} {'vote of 12':>10}"
                  f"   {'debate - vote12':>15}")
            for g in GROUPS:
                r = np.array(rows[g], dtype=float).reshape(-1, 3)
                if len(r) == 0:
                    continue
                m = 100 * r.mean(0)
                print(f"  {g:<22} {100 * len(r) / n:5.1f}% {len(r):4d}   {m[0]:12.1f} {m[1]:7.1f} {m[2]:10.1f}"
                      f"   {m[1] - m[2]:+15.1f}")
            # where do debate and the vote of 12 disagree?
            all_r = [x for g in GROUPS for x in rows[g]]
            only_d = sum(1 for _, d, v in all_r if d and not v)
            only_v = sum(1 for _, d, v in all_r if v and not d)
            print(f"  Questions only debate gets right: {only_d};  only the vote of 12: {only_v}")
            for g in GROUPS:
                od = sum(1 for _, d, v in rows[g] if d and not v)
                ov = sum(1 for _, d, v in rows[g] if v and not d)
                if od or ov:
                    print(f"    {g:<22} debate only {od:3d}   vote only {ov:3d}")


if __name__ == "__main__":
    main(sys.argv[1:])
