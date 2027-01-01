"""Paired significance tests between methods, question by question (GSM8K).

Every run uses the same 500 questions (same seed), so two methods can be
compared on exactly the same questions:
  - McNemar's exact test on the questions where only one method is right
    (the standard paired test for two classifiers),
  - a paired bootstrap 95% confidence interval for the accuracy difference.

Run from llm_multiagent_debate/gsm (venv_debate):
  python significance.py            # all comparisons available in runs/
"""
import os
from math import comb

import numpy as np

from analyze_debate import is_correct, load, majority

RUNS = "runs"


def correctness(path, how):
    """{question index: 0/1} for one aggregation of one run file."""
    rows = load(path)
    out = []
    for answers, gold in rows:
        if how == "final":          # majority of the agents' last answers
            pred = majority([a[-1] for a in answers])
        elif how == "vote":         # majority of all independent samples
            pred = majority([a[0] for a in answers])
        elif how == "single":       # agent 0, first answer
            pred = answers[0][0]
        elif how == "round1":       # majority of the agents' first answers
            pred = majority([a[0] for a in answers])
        out.append(int(is_correct(pred, gold)))
    return np.array(out)


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p-value from the discordant pairs."""
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    n = only_a + only_b
    if n == 0:
        return 1.0, only_a, only_b
    k = min(only_a, only_b)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p), only_a, only_b


def bootstrap_ci(a, b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = 100 * d[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def compare(label, fa, how_a, fb, how_b):
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return
    a, b = correctness(fa, how_a), correctness(fb, how_b)
    if len(a) != len(b):
        print(f"  {label}: different question counts ({len(a)} vs {len(b)}), skipped")
        return
    p, only_a, only_b = mcnemar_exact(a, b)
    lo, hi = bootstrap_ci(a, b)
    diff = 100 * (a.mean() - b.mean())
    star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    print(f"  {label:<42} {100*a.mean():5.1f} vs {100*b.mean():5.1f}   diff {diff:+5.1f}  "
          f"[{lo:+5.1f}, {hi:+5.1f}]   only A {only_a:3d} / only B {only_b:3d}   p = {p:.3g} {star}")


def main():
    print("Paired tests on the same questions. diff = A - B in accuracy points,")
    print("[95% bootstrap CI]; p = exact McNemar test. * p<0.05, ** p<0.01, *** p<0.001\n")
    for model in sorted(os.listdir(RUNS)):
        d = os.path.join(RUNS, model)
        f = lambda name: os.path.join(d, name)
        if not os.path.exists(f("debate_a3_r4.json")):
            continue
        print(f"== {model}")
        compare("A debate (12 calls) vs B vote of 12", f("debate_a3_r4.json"), "final", f("sample_12.json"), "vote")
        compare("A debate vs B single agent", f("debate_a3_r4.json"), "final", f("debate_a3_r4.json"), "single")
        compare("A debate vs B vote of round 1 (3 answers)", f("debate_a3_r4.json"), "final", f("debate_a3_r4.json"), "round1")
        compare("A debate vs B self-reflection", f("debate_a3_r4.json"), "final", f("debate_a1_r4.json"), "final")
        compare("A stubborn debate vs B debate", f("debate_a3_r4_stubborn.json"), "final", f("debate_a3_r4.json"), "final")
        print()

    print("== Fine-tuning (A fine-tuned vs B base model)")
    for size in ["1.5B", "3B"]:
        base = os.path.join(RUNS, f"Qwen2.5-{size}-Instruct")
        for tag in ["dpo", "sft", "dpo_accept2"]:
            ft = os.path.join(RUNS, f"Qwen2.5-{size}-Instruct-{tag}")
            compare(f"{size} {tag}: debate vs base debate", f"{ft}/debate_a3_r4.json", "final", f"{base}/debate_a3_r4.json", "final")
            compare(f"{size} {tag}: vote vs base vote", f"{ft}/sample_12.json", "vote", f"{base}/sample_12.json", "vote")
            compare(f"{size} {tag}: debate vs base vote", f"{ft}/debate_a3_r4.json", "final", f"{base}/sample_12.json", "vote")
            compare(f"{size} {tag}: debate vs its own vote", f"{ft}/debate_a3_r4.json", "final", f"{ft}/sample_12.json", "vote")


if __name__ == "__main__":
    main()
