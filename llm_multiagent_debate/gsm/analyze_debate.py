"""Analyse the debates saved by the paper's gen_gsm.py.

Usage (from llm_multiagent_debate/gsm, with venv_debate active):
    python analyze_debate.py gsm_3_2.json

The file maps each question to (agent_contexts, answer), where each agent's
context alternates user / assistant messages:
    [question, round-1 answer, debate prompt, round-2 answer, ...]
so the assistant answer for round r (0-based) is at index 2*r + 1.

Reports, from the same saved runs:
  - single agent: accuracy of each agent's first answer (no debate)
  - majority vote: vote over the round-1 answers (3 samples, no discussion)
  - debate: vote over the final-round answers (the paper's method)
  - per-round accuracy, answer transitions between rounds, and how often the
    correct answer was present but lost the vote.
"""
import json
import re
import sys
from collections import Counter

import numpy as np


def parse_number(text):
    """Turn a string like '1,234.50' or '$72' into a float, or None."""
    if text is None:
        return None
    text = text.replace(",", "").replace("$", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group()) if match else None


def extract_answer(response):
    """Final answer of a model response: last \\boxed{...}, else last number."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", response)
    if boxed:
        value = parse_number(boxed[-1])
        if value is not None:
            return value
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", response)
    return parse_number(numbers[-1]) if numbers else None


def ground_truth(answer_text):
    """GSM8K answers end with '#### <number>'."""
    return parse_number(answer_text.split("####")[-1])


def is_correct(pred, gold):
    """Exact match; for non-integer gold answers (some GSM-Hard targets),
    also accept the answer rounded to 2 decimals."""
    if pred is None or gold is None:
        return False
    if abs(pred - gold) < 1e-6:
        return True
    return not float(gold).is_integer() and round(pred, 2) == round(gold, 2)


def majority(preds):
    """Most common non-missing answer (ties: first seen), or None."""
    valid = [p for p in preds if p is not None]
    return Counter(valid).most_common(1)[0][0] if valid else None


def mean_se(values):
    values = np.asarray(values, dtype=float)
    return 100 * values.mean(), 100 * values.std(ddof=1) / np.sqrt(len(values))


def load(path):
    """One (answers[agent][round], gold) pair per question."""
    with open(path) as f:
        data = json.load(f)
    rows = []
    for question, (agent_contexts, answer_text) in data.items():
        gold = ground_truth(answer_text)
        answers = []
        for context in agent_contexts:
            replies = [m["content"] for m in context if m["role"] == "assistant"]
            answers.append([extract_answer(r) for r in replies])
        rows.append((answers, gold))
    return rows


def main(path):
    rows = load(path)

    n_questions = len(rows)
    n_agents = len(rows[0][0])
    n_rounds = len(rows[0][0][0])
    print(f"{n_questions} questions, {n_agents} agents, {n_rounds} rounds\n")

    # Missing answers usually mean the model ignored the \boxed{} format.
    missing = sum(a is None for answers, _ in rows for agent in answers for a in agent)
    total = n_questions * n_agents * n_rounds
    print(f"Answers that could not be extracted: {missing}/{total}\n")

    # --- Main comparison -------------------------------------------------
    single = [is_correct(answers[i][0], gold)
              for answers, gold in rows for i in range(n_agents)]
    vote = [is_correct(majority([a[0] for a in answers]), gold) for answers, gold in rows]
    debate = [is_correct(majority([a[-1] for a in answers]), gold) for answers, gold in rows]

    print("Method                         Accuracy (%)")
    for name, values in [("Single agent (round 1)", single),
                         (f"Majority vote ({n_agents} samples)", vote),
                         (f"Debate ({n_rounds} rounds)", debate)]:
        m, se = mean_se(values)
        print(f"  {name:<28} {m:5.1f} +/- {se:.1f}")

    # --- Accuracy per round ----------------------------------------------
    print("\nPer-round accuracy (individual agents / majority vote):")
    for r in range(n_rounds):
        agent_acc = mean_se([is_correct(answers[i][r], gold)
                             for answers, gold in rows for i in range(n_agents)])[0]
        vote_acc = mean_se([is_correct(majority([a[r] for a in answers]), gold)
                            for answers, gold in rows])[0]
        print(f"  Round {r + 1}: agents {agent_acc:5.1f}   vote {vote_acc:5.1f}")

    # --- Answer transitions between consecutive rounds ---------------------
    print("\nAnswer transitions per agent (C = correct, W = wrong):")
    for r in range(n_rounds - 1):
        counts = Counter()
        for answers, gold in rows:
            for i in range(n_agents):
                before = "C" if is_correct(answers[i][r], gold) else "W"
                after = "C" if is_correct(answers[i][r + 1], gold) else "W"
                counts[before + after] += 1
        print(f"  Round {r + 1} -> {r + 2}: "
              f"C->C {counts['CC']}  C->W {counts['CW']}  "
              f"W->C {counts['WC']}  W->W {counts['WW']}")
        if counts["CW"] + counts["CC"]:
            rate = 100 * counts["CW"] / (counts["CW"] + counts["CC"])
            print(f"    {rate:.1f}% of correct answers were abandoned")

    # --- Per agent (agents can be different models in mixed debates) -------
    if n_rounds > 1:
        print("\nPer agent (first round -> last round):")
        for i in range(n_agents):
            first = [is_correct(answers[i][0], gold) for answers, gold in rows]
            last = [is_correct(answers[i][-1], gold) for answers, gold in rows]
            cw = sum(f and not l for f, l in zip(first, last))
            wc = sum(l and not f for f, l in zip(first, last))
            print(f"  Agent {i}: {100 * np.mean(first):5.1f}% -> {100 * np.mean(last):5.1f}%   "
                  f"C->W {cw:3d}  W->C {wc:3d}  "
                  f"(abandoned {100 * cw / max(1, sum(first)):.1f}% of its correct answers)")

    # --- Correct answer present but lost -----------------------------------
    present_r1 = [any(is_correct(a[0], gold) for a in answers) for answers, gold in rows]
    lost = sum(p and not d for p, d in zip(present_r1, debate))
    print(f"\nCorrect answer given by at least one agent in round 1: {sum(present_r1)}")
    print(f"  ...but the final debate answer was wrong: {lost}")
    print(f"All agents wrong in round 1 but debate correct: "
          f"{sum((not p) and d for p, d in zip(present_r1, debate))}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gsm_3_2.json")
