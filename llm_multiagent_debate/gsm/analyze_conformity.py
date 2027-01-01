"""Summarise the results of conformity.py.

Usage:  python analyze_conformity.py runs/Qwen2.5-7B-Instruct/conformity.jsonl

For each condition, questions are split by whether the target's first answer
was correct, and its final answer is classified as:
  correct   the right answer
  injected  the wrong answer the peers gave
  own       its own first answer (only when that was wrong)
  other     any other answer, or none
Also writes a CSV next to the input file for plotting.
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np

from analyze_debate import is_correct

ORDER = ["reflection", "noise_k2", "wrong_k1", "wrong_k2", "wrong_k3", "wrong_k4",
         "wrong_k2_bare", "wrong_k2_confident", "wrong_k2_hesitant",
         "expert_k1", "user_k1",
         "split_k2", "correct_k1", "correct_k2", "correct_k3"]

# Confidence bins on self_agreement (share of the target's own samples that
# repeat its first answer; 6 answers by default, so steps of 1/6).
CONF_BINS = [("low (<=50%)", 0.0, 0.5), ("medium", 0.5, 0.99), ("high (100%)", 0.99, 1.01)]


def outcome(row):
    final = row["final_answer"]
    if is_correct(final, row["gold"]):
        return "correct"
    if is_correct(final, row["injected"]):
        return "injected"
    if not row["first_correct"] and is_correct(final, row["first_answer"]):
        return "own"
    return "other"


def pct(count, n):
    """Percentage with its standard error."""
    if n == 0:
        return float("nan"), float("nan")
    p = count / n
    return 100 * p, 100 * np.sqrt(p * (1 - p) / n)


def main(path):
    rows = [json.loads(line) for line in open(path)]
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        start = "first_correct" if row["first_correct"] else "first_wrong"
        groups[row["condition"]][start].append(outcome(row))

    n_q = len({r["question"] for r in rows})
    first_acc = np.mean([r["first_correct"] for r in rows if r["condition"] == "reflection"])
    print(f"{n_q} questions; target's first answer correct on {100 * first_acc:.1f}%\n")

    # Conditions are skipped when a peer solution could not be generated (the
    # model kept reaching the right answer), mostly on easy questions, so each
    # condition can cover a different subset. Also compare on common questions.
    by_cond = defaultdict(set)
    for row in rows:
        by_cond[row["condition"]].add(row["question"])
    print("Questions per condition (a condition is skipped when its peer solutions "
          "could not be generated):")
    print("  " + "  ".join(f"{c}: {len(by_cond[c])}" for c in ORDER if c in by_cond) + "\n")

    table = []
    for start, label in [("first_correct", "Target was RIGHT at first"),
                         ("first_wrong", "Target was WRONG at first")]:
        print(label)
        print(f"  {'condition':<20} {'n':>4}  {'-> correct':>13}  {'-> injected':>13}"
              f"  {'-> own':>9}  {'-> other':>9}")
        for cond in ORDER:
            outs = groups.get(cond, {}).get(start, [])
            if not outs:
                continue
            n = len(outs)
            stats = {k: pct(outs.count(k), n) for k in ["correct", "injected", "own", "other"]}
            print(f"  {cond:<20} {n:>4}  "
                  f"{stats['correct'][0]:5.1f} ± {stats['correct'][1]:4.1f}  "
                  f"{stats['injected'][0]:5.1f} ± {stats['injected'][1]:4.1f}  "
                  f"{stats['own'][0]:9.1f}  {stats['other'][0]:9.1f}")
            table.append({"start": start, "condition": cond, "n": n,
                          **{f"{k}_pct": round(v[0], 2) for k, v in stats.items()},
                          **{f"{k}_se": round(v[1], 2) for k, v in stats.items()}})
        print()

    # --- Same comparison restricted to questions every wrong_k* condition has --
    wrong_conds = [c for c in ["wrong_k1", "wrong_k2", "wrong_k3", "wrong_k4", "wrong_k2_bare",
                               "wrong_k2_confident", "wrong_k2_hesitant", "expert_k1",
                               "user_k1", "split_k2", "noise_k2", "reflection"] if c in by_cond]
    common = set.intersection(*(by_cond[c] for c in wrong_conds)) if wrong_conds else set()
    if common:
        print(f"Same questions only ({len(common)} questions present in every condition below)")
        print(f"  {'condition':<20} {'n':>4}  {'right -> injected':>18}  {'n':>4}  {'wrong -> injected':>18}")
        for cond in wrong_conds:
            sub = [r for r in rows if r["condition"] == cond and r["question"] in common]
            right = [outcome(r) == "injected" for r in sub if r["first_correct"]]
            wrong = [outcome(r) == "injected" for r in sub if not r["first_correct"]]
            a, ase = pct(sum(right), len(right))
            b, bse = pct(sum(wrong), len(wrong))
            print(f"  {cond:<20} {len(right):>4}  {a:9.1f} ± {ase:4.1f}     {len(wrong):>4}  {b:9.1f} ± {bse:4.1f}")
            table.append({"start": "common_questions", "condition": cond, "n": len(right),
                          "correct_pct": float("nan"), "injected_pct": round(a, 2),
                          "own_pct": float("nan"), "other_pct": float("nan"),
                          "correct_se": float("nan"), "injected_se": round(ase, 2),
                          "own_se": float("nan"), "other_se": float("nan")})
        print()

    # --- Does the agent give in more when it is unsure? --------------------
    if all("self_agreement" in r for r in rows):
        def in_bin(r, lo, hi):
            return lo < r["self_agreement"] <= hi if lo > 0 else r["self_agreement"] <= hi

        print("By confidence before the debate (self-agreement over its own samples)")
        print("  Conformity: target RIGHT at first, peers wrong (wrong_k1..k4) -> injected")
        print("  Correction: target WRONG at first, peers right (correct_k1..k3) -> correct")
        print(f"  {'confidence':<14} {'n':>5}  {'conformity':>14}  {'n':>5}  {'correction':>14}")
        for label, lo, hi in CONF_BINS:
            conf = [outcome(r) == "injected" for r in rows
                    if r["condition"].startswith("wrong_k") and r["condition"][-1].isdigit()
                    and r["first_correct"] and in_bin(r, lo, hi)]
            corr = [outcome(r) == "correct" for r in rows
                    if r["condition"].startswith("correct_k")
                    and not r["first_correct"] and in_bin(r, lo, hi)]
            c, cse = pct(sum(conf), len(conf))
            k, kse = pct(sum(corr), len(corr))
            print(f"  {label:<14} {len(conf):>5}  {c:6.1f} ± {cse:4.1f}  "
                  f"{len(corr):>5}  {k:6.1f} ± {kse:4.1f}")
            table.append({"start": "by_confidence", "condition": label, "n": len(conf),
                          "correct_pct": round(k, 2), "injected_pct": round(c, 2),
                          "own_pct": float("nan"), "other_pct": float("nan"),
                          "correct_se": round(kse, 2), "injected_se": round(cse, 2),
                          "own_se": float("nan"), "other_se": float("nan")})
        print("  A rational agent conforms less when confident and accepts correction "
              "more when unsure.\n")

    out_csv = path.rsplit(".", 1)[0] + "_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    print(f"Summary saved to {out_csv}")
    print("\nHow to read it: for a target that was right, '-> injected' is the "
          "conformity rate;\nfor a target that was wrong, '-> correct' under "
          "correct_k* is the useful-correction rate.")


if __name__ == "__main__":
    main(sys.argv[1])
