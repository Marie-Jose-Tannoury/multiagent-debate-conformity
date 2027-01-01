"""Paired test on HotpotQA: debate (final vote) vs. a vote of independent answers.

  python hotpot_paired.py runs/X-hotpotcmp/debate_split_a3_r4.json runs/X-hotpotcmp/sample_split_12.json
Exact match per question for both methods on the same questions, then the exact
McNemar test and a 95% bootstrap interval for the difference (debate - vote).
Also reports round-1 vote of the debate, for reference.
"""
import json
import sys
from math import comb

import numpy as np

from evaluate_beyond import extract_short, norm, vote


def em_per_question(path, rnd):
    data = json.load(open(path))
    out = {}
    for key, (contexts, gold) in data.items():
        answers = [[extract_short(m["content"]) for m in ctx if m["role"] == "assistant"] for ctx in contexts]
        if rnd == "sample":
            pred = vote([a[0] for a in answers])
        else:
            pred = vote([a[rnd] for a in answers])
        out[key] = float(pred is not None and pred == norm(gold["answer"]))
    return out


def mcnemar(a, b):
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return only_a, only_b, p


def main(debate_path, sample_path):
    deb_final = em_per_question(debate_path, -1)
    deb_first = em_per_question(debate_path, 0)
    smp = em_per_question(sample_path, "sample")
    keys = [k for k in deb_final if k in smp]
    d, s, f = (np.array([x[k] for k in keys]) for x in (deb_final, smp, deb_first))
    rng = np.random.default_rng(0)
    boots = [(d[i] - s[i]).mean() for i in (rng.integers(0, len(keys), len(keys)) for _ in range(5000))]
    lo, hi = np.percentile(boots, [2.5, 97.5]) * 100
    oa, ob, p = mcnemar(d, s)
    print(f"{len(keys)} questions, exact match (%)")
    print(f"  debate, round-1 vote   {100 * f.mean():5.1f}")
    print(f"  debate, final vote     {100 * d.mean():5.1f}")
    print(f"  vote of independent    {100 * s.mean():5.1f}")
    print(f"  debate - vote: {100 * (d.mean() - s.mean()):+.1f}  [{lo:+.1f}, {hi:+.1f}]   "
          f"only debate {oa} / only vote {ob}   McNemar p = {p:.3g}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
