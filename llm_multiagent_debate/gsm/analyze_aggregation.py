"""Better ways to turn a debate into a final answer, computed on saved debates.

Usage (no GPU needed):
  python analyze_aggregation.py runs/*/debate_a3_r4.json

For each debate file, compares:
  final vote       majority of the last round (the paper's method)
  round-1 vote     majority of the first answers (no discussion)
  all-rounds vote  majority of every answer from every round
  stability vote   each agent votes for its final answer, weighted by how
                   many rounds it gave that answer
  adaptive         keep the round-1 answer when all agents agree, debate
                   only when they disagree
  early stop       stop at the first round where all agents agree
with the average number of model calls per question each one needs. When the
same folder has sample_12.json (independent answers), it also reports plain
majority voting at the same number of calls, the fair comparison.
Writes aggregation_summary.csv in the current folder.
"""
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

from analyze_debate import is_correct, load, majority


def weighted_majority(weights):
    """weights: dict answer -> weight; None answers ignored."""
    weights = {a: w for a, w in weights.items() if a is not None}
    return max(weights, key=weights.get) if weights else None


def all_agree(answers):
    return answers[0] is not None and all(is_correct(a, answers[0]) for a in answers)


def methods(answers):
    """(answer, model calls) for each method, for one question."""
    n_agents, n_rounds = len(answers), len(answers[0])
    full = n_agents * n_rounds
    rnd = lambda r: [a[r] for a in answers]
    out = {
        "final vote": (majority(rnd(-1)), full),
        "round-1 vote": (majority(rnd(0)), n_agents),
        "all-rounds vote": (majority([x for a in answers for x in a]), full),
    }
    stability = defaultdict(float)
    for a in answers:
        stability[a[-1]] += sum(is_correct(x, a[-1]) for x in a)
    out["stability vote"] = (weighted_majority(stability), full)
    out["adaptive"] = ((rnd(0)[0], n_agents) if all_agree(rnd(0))
                       else (majority(rnd(-1)), full))
    for r in range(n_rounds):
        if all_agree(rnd(r)):
            out["early stop"] = (rnd(r)[0], n_agents * (r + 1))
            break
    else:
        out["early stop"] = (majority(rnd(-1)), full)
    return out


def vote_curve(sample_path):
    """Accuracy of majority voting with the first k independent answers."""
    rows = load(sample_path)
    k_max = len(rows[0][0])
    return {k: np.mean([is_correct(majority([a[0] for a in answers[:k]]), gold)
                        for answers, gold in rows])
            for k in range(1, k_max + 1)}


def vote_at(curve, calls):
    """Voting accuracy at a (possibly fractional) number of calls."""
    if not curve or calls > max(curve):
        return float("nan")
    lo, hi = int(np.floor(calls)), int(np.ceil(calls))
    lo = max(lo, 1)
    if lo == hi:
        return curve[lo]
    return curve[lo] + (calls - lo) * (curve[hi] - curve[lo])


def main(paths):
    table = []
    for path in paths:
        rows = load(path)
        n_agents, n_rounds = len(rows[0][0]), len(rows[0][0][0])
        sample_path = os.path.join(os.path.dirname(path), "sample_12.json")
        curve = vote_curve(sample_path) if os.path.exists(sample_path) else {}

        results = defaultdict(lambda: ([], []))
        for answers, gold in rows:
            for name, (ans, calls) in methods(answers).items():
                results[name][0].append(is_correct(ans, gold))
                results[name][1].append(calls)

        unanimous = np.mean([all_agree([a[0] for a in answers]) for answers, _ in rows])
        print(f"\n=== {path}  ({len(rows)} questions, {n_agents} agents, {n_rounds} rounds)")
        print(f"All agents agree in round 1 on {100 * unanimous:.1f}% of questions")
        print(f"  {'method':<16} {'accuracy':>14} {'calls':>7}   {'vote, same calls':>16}")
        for name in ["final vote", "round-1 vote", "all-rounds vote",
                     "stability vote", "adaptive", "early stop"]:
            correct, calls = results[name]
            acc = 100 * np.mean(correct)
            se = 100 * np.std(correct, ddof=1) / np.sqrt(len(correct))
            mean_calls = np.mean(calls)
            matched = 100 * vote_at(curve, mean_calls)
            print(f"  {name:<16} {acc:6.1f} ± {se:4.1f}  {mean_calls:7.1f}   {matched:16.1f}")
            table.append({"file": path, "method": name, "accuracy": round(acc, 2),
                          "se": round(se, 2), "calls": round(mean_calls, 2),
                          "vote_same_calls": round(matched, 2)})
        if curve:
            print("  Majority voting with k independent answers: "
                  + "  ".join(f"k={k}: {100 * v:.1f}" for k, v in curve.items() if k in (1, 3, 6, 9, 12)))

    with open("aggregation_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    print("\nSummary saved to aggregation_summary.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
