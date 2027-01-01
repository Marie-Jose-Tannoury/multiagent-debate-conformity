"""Shared by build_judge_data.py and judge_eval.py: how the judge sees a question."""
import random
import re

from analyze_debate import extract_answer

MAX_CHARS = 1200   # keep the end of each solution (where the reasoning concludes)


def candidates_from(contexts, mode):
    """All answers of a debate (every agent, every round) or of independent samples."""
    texts = [m["content"] for ctx in contexts for m in ctx if m["role"] == "assistant"]
    return [t for t in texts if not t.startswith("[API ERROR]")]


def judge_prompt(question, solutions, rng=None):
    sols = list(solutions)
    if rng is not None:
        rng.shuffle(sols)
    parts = []
    for k, s in enumerate(sols, 1):
        s = s if len(s) <= MAX_CHARS else "..." + s[-MAX_CHARS:]
        parts.append(f"Solution {k}:\n{s}")
    text = (f"Question: {question}\n\nHere are {len(sols)} candidate solutions written by other students. "
            f"Some may be wrong, even if most of them agree.\n\n" + "\n\n".join(parts) +
            "\n\nWhich final answer is correct? Reply with one sentence of the form "
            "'The answer is \\boxed{...}.'")
    return [{"role": "user", "content": text}]


def judge_answer(text):
    return extract_answer(text)


def answer_target(value):
    v = int(value) if float(value).is_integer() else value
    return f"The answer is \\boxed{{{v}}}."
