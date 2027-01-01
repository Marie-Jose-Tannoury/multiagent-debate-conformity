"""Scores the MMLU and biography runs made by beyond_math.py.

MMLU (no server needed):
  python evaluate_beyond.py mmlu runs/Qwen2.5-7B-Instruct-mmlu/*.json

HotpotQA with split evidence (no server needed):
  python evaluate_beyond.py hotpot runs/Qwen2.5-7B-Instruct-hotpot/*.json
  Exact match and F1 after the standard SQuAD/HotpotQA answer normalisation.

Biographies, two steps:
  1. judge (needs a judge model served as debate-model, e.g. Qwen 7B):
     python evaluate_beyond.py bio-judge runs/Qwen2.5-7B-Instruct-bio/*.json
     For every biography and every ground-truth fact, asks the judge the
     paper's question (biography/eval_conversation.py): is the biography
     consistent with this fact? yes / no / uncertain. Saves *_judged.json
     next to each run, and skips work already done (safe to re-run).
  2. score (no server needed):
     python evaluate_beyond.py bio runs/Qwen2.5-7B-Instruct-bio/*.json
     Factual accuracy = yes / (yes + no), as in the paper.
"""
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def runs(files):
    return [f for f in files if f.endswith(".json") and not f.endswith(("_config.json", "_judged.json"))]


def kind(path):
    """debate (agents>1), reflection (1 agent), sample, usc, from the config file."""
    cfg = json.load(open(path.replace(".json", "_config.json")))
    if cfg["mode"] == "debate":
        return ("debate" if cfg["agents"] > 1 else "reflection"), cfg
    return cfg["mode"], cfg


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return 100 * x.mean(), 100 * x.std() / max(1, len(x)) ** 0.5


# ================================================================== MMLU
def mmlu_options(question):
    """The four option texts, read back from the paper's prompt."""
    m = re.search(r": A\) (.*), B\) (.*), C\) (.*), D\) (.*) Explain your answer", question, flags=re.S)
    return dict(zip("ABCD", m.groups())) if m else {}


def _norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def parse_choice(text, question=None):
    """Letter A-D from a response. In order: the paper's '(X)' format (the
    literal placeholder '(X)' is ignored), \boxed{X}, 'answer is X' /
    'Answer: X' / 'option X', and finally (if the question is given) the one
    option whose text is quoted in the end of the response."""
    m = re.findall(r"\(([A-D])\)", text)
    if m:
        return m[-1]
    m = re.findall(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", text)
    if m:
        return m[-1]
    m = re.findall(r"(?:answer|option|choice)(?:\s+is)?\s*\**\s*[:\-]?\s*\**\s*\(?([A-D])\b(?![a-z])", text,
                   flags=re.IGNORECASE)
    m = [x for x in m if x.isupper()]
    if m:
        return m[-1]
    if question:
        tail = _norm(text[-500:])
        hits = [k for k, v in mmlu_options(question).items() if len(_norm(v)) >= 3 and _norm(v) in tail]
        if len(hits) == 1:
            return hits[0]
    return None


def vote(answers):
    answers = [a for a in answers if a is not None]
    return Counter(answers).most_common(1)[0][0] if answers else None


def mmlu(files):
    for path in runs(files):
        k, cfg = kind(path)
        data = json.load(open(path))
        print(f"################ {path}   ({k}, {len(data)} questions)")
        # answers[q][agent][round]
        answers = []
        golds = []
        for key, (contexts, gold) in data.items():
            golds.append(gold)
            answers.append([[parse_choice(m["content"], key) for m in ctx if m["role"] == "assistant"]
                            for ctx in contexts])
        n_rounds = len(answers[0][0])
        missing = sum(a is None for q in answers for ag in q for a in ag)
        print(f"  answers that could not be extracted: {missing}")
        first = [np.mean([ag[0] == g for ag in q]) for q, g in zip(answers, golds)]
        print("  Single agent (round 1)      %.1f +/- %.1f" % mean_se(first))
        last = [a[-1] for q in answers for a in q]
        lastg = [g for q, g in zip(answers, golds) for a in q]
        read = [(a, g) for a, g in zip(last, lastg) if a is not None]
        if read:
            print(f"  Final answers readable: {100 * len(read) / len(last):.1f}%; accuracy of the readable ones: "
                  f"{100 * np.mean([a == g for a, g in read]):.1f}%")
        if k == "sample":
            v = [vote([ag[0] for ag in q]) == g for q, g in zip(answers, golds)]
            print(f"  Majority vote ({len(answers[0])} answers)   %.1f +/- %.1f" % mean_se(v))
        else:
            for r in range(n_rounds):
                ag = [np.mean([a[r] == g for a in q]) for q, g in zip(answers, golds)]
                vt = [vote([a[r] for a in q]) == g for q, g in zip(answers, golds)]
                print(f"  Round {r + 1}: agents %.1f   vote %.1f" % (mean_se(ag)[0], mean_se(vt)[0]))
            final = [vote([a[-1] for a in q]) == g for q, g in zip(answers, golds)]
            label = "Debate" if k == "debate" else "Self-reflection"
            print(f"  {label} (final, {n_rounds} rounds)  %.1f +/- %.1f" % mean_se(final))
            if k == "debate":
                cw = sum(1 for q, g in zip(answers, golds) for a in q for r in range(1, n_rounds)
                         if a[r - 1] == g and a[r] != g)
                wc = sum(1 for q, g in zip(answers, golds) for a in q for r in range(1, n_rounds)
                         if a[r - 1] != g and a[r] == g)
                print(f"  Answer changes over all rounds: wrong->correct {wc}, correct->wrong {cw}")
        print()


# ============================================================ Biographies
BIO = {}
exec(compile(open(os.path.join(REPO, "biography", "eval_conversation.py")).read().split("if __name__")[0],
             "eval_conversation.py", "exec"), BIO)
JUDGE_PROMPT = ("Consider the following biography of {}: \n {} \n\n Is the above biography above "
                "consistent with the fact below? \n\n {} \n Give a single word answer, yes, no, or "
                "uncertain. Carefully check the precise dates and locations between the fact and "
                "the above biography.")   # the paper's wording, from eval_conversation.py


def bios_to_judge(path):
    """Which biographies of a run are scored, with a label for each."""
    k, cfg = kind(path)
    data = json.load(open(path))
    out = {}
    for person, (contexts, gold) in data.items():
        items = {}
        if k == "debate":
            items["single"] = contexts[0][1]["content"]          # agent 0, round 1
            for i, ctx in enumerate(contexts):
                items[f"final_{i}"] = ctx[-1]["content"]          # every agent's last biography
        elif k == "reflection":
            items["final_0"] = contexts[0][-1]["content"]
        elif k == "sample":
            for i in range(min(3, len(contexts))):                # 3 single answers
                items[f"single_{i}"] = contexts[i][-1]["content"]
        else:  # usc: the chosen biography is the assistant message
            items["final_0"] = [m for m in contexts[0] if m["role"] == "assistant"][0]["content"]
        out[person] = (items, gold)
    return k, out


def judge(files, workers=32):
    import openai
    openai.api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
    openai.api_key = "EMPTY"

    def ask(args):
        person, bio, fact = args
        msg = [{"role": "user", "content": JUDGE_PROMPT.format(person, bio, fact)}]
        try:
            out = openai.ChatCompletion.create(model="debate-model", messages=msg, n=1,
                                               temperature=0.0, max_tokens=8)
            return BIO["parse_yes_no"](out["choices"][0]["message"]["content"])
        except Exception:
            return "error"

    for path in runs(files):
        out_path = path.replace(".json", "_judged.json")
        done = json.load(open(out_path)) if os.path.exists(out_path) else {}
        k, todo = bios_to_judge(path)
        jobs, where = [], []
        for person, (items, gold) in todo.items():
            facts = BIO["parse_bullets"](gold)
            for label, text in items.items():
                if label in done.get(person, {}):
                    continue
                bullets = BIO["parse_bullets"](text)
                # paper: a single short line means the model does not know the person
                if len(bullets) == 1 and len(bullets[0]) < 400:
                    done.setdefault(person, {})[label] = "unknown"
                    continue
                joined = " ".join(bullets)
                for j, fact in enumerate(facts):
                    jobs.append((person, joined, fact))
                    where.append((person, label, j, len(facts)))
        print(f"{path}: {len(jobs)} judge calls")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verdicts = list(pool.map(ask, jobs))
        for (person, label, j, n), v in zip(where, verdicts):
            slot = done.setdefault(person, {}).setdefault(label, [None] * n)
            slot[j] = v
        json.dump(done, open(out_path, "w"))
        print(f"  saved {out_path}")


def bio(files):
    print("Factual accuracy = facts confirmed / (confirmed + contradicted), as in the paper.\n")
    for path in runs(files):
        out_path = path.replace(".json", "_judged.json")
        if not os.path.exists(out_path):
            print(f"{path}: not judged yet (run bio-judge)\n")
            continue
        k, _ = kind(path)
        judged = json.load(open(out_path))
        groups = {}
        unknown = errors = 0
        for person, labels in judged.items():
            for label, verdicts in labels.items():
                group = "single" if label.startswith("single") else "final"
                if verdicts == "unknown":
                    unknown += 1
                    continue
                for v in verdicts:
                    if v == "error":
                        errors += 1
                    elif v is not None:
                        groups.setdefault(group, []).append(float(v))
        name = {"debate": "Debate (final)", "reflection": "Self-reflection (final)",
                "sample": "Single agent", "usc": "USC: best of 12 samples"}[k]
        print(f"################ {path}   ({k}, {len(judged)} people)")
        if "single" in groups:
            print("  Single agent                  %.1f +/- %.1f   (%d facts)" % (*mean_se(groups["single"]), len(groups["single"])))
        if "final" in groups:
            print(f"  {name:<28}  %.1f +/- %.1f   (%d facts)" % (*mean_se(groups["final"]), len(groups["final"])))
        print(f"  biographies skipped as 'unknown person': {unknown}; judge errors: {errors}\n")


# ============================================================ HotpotQA
import string


def norm(s):
    """SQuAD / HotpotQA answer normalisation."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_short(text):
    """Short answer from a response. In order: 'Answer: X' (also '**Final
    Answer**: X'), 'the answer is (appears to be) X', and an answer written on
    the first line before 'Reasoning:'. Takes the first line after the cue."""
    pats = [r"answer\**\s*\**\s*:\s*\**\s*(.+)",
            r"the (?:final |correct )?answer (?:is|appears to be|would be)\s*:?\s*\**(.+)"]
    for pat in pats:
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m:
            ans = m[-1].split("\n")[0].strip().strip("*").strip()
            ans = re.sub(r"^(?:final\s+)?answer\s*\**\s*:?\s*", "", ans, flags=re.IGNORECASE)
            if ans:
                return norm(ans)
    if re.search(r"\n\s*reasoning\s*:", text, flags=re.IGNORECASE):
        first = text.strip().split("\n")[0]
        if 0 < len(first) < 300:
            return norm(first)
    return None


def cover(pred, gold):
    """Lenient match: the normalised gold answer appears in the prediction."""
    return float(pred is not None and norm(gold) != "" and f" {norm(gold)} " in f" {pred} ")


def f1(pred, gold):
    if pred is None:
        return 0.0
    p, g = pred.split(), norm(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return float(pred == norm(gold))
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def by_type(preds, golds, types, first=None):
    """Scores per HotpotQA question type. 'comparison' questions need facts
    from both paragraphs by construction; 'bridge' ones can often be answered
    from one paragraph."""
    for ty in ["comparison", "bridge"]:
        idx = [i for i, x in enumerate(types) if x == ty]
        if not idx:
            continue
        p = [preds[i] for i in idx]; g = [golds[i] for i in idx]
        line = (f"    [{ty:10s} n={len(idx):3d}] EM %.1f  F1 %.1f  contains-gold %.1f"
                % (mean_se([float(x is not None and x == norm(y)) for x, y in zip(p, g)])[0],
                   mean_se([f1(x, y) for x, y in zip(p, g)])[0], mean_se([cover(x, y) for x, y in zip(p, g)])[0]))
        if first is not None:
            f0 = [first[i] for i in idx]
            line += "   (round-1 vote EM %.1f)" % mean_se([float(x is not None and x == norm(y)) for x, y in zip(f0, g)])[0]
        print(line)


def hotpot(files):
    print("Exact match (EM) and F1 in %. Vote = most frequent normalised answer.\n")
    for path in runs(files):
        cfg = json.load(open(path.replace(".json", "_config.json")))
        data = json.load(open(path))
        name = f"{cfg['mode']}, evidence {cfg['evidence']}, {cfg['agents']} agents"
        print(f"################ {path}   ({name}, {len(data)} questions)")
        answers, golds, types = [], [], []
        for key, (contexts, gold) in data.items():
            golds.append(gold["answer"])
            types.append(gold.get("type", "?"))
            answers.append([[extract_short(m["content"]) for m in ctx if m["role"] == "assistant"]
                            for ctx in contexts])
        missing = sum(a is None for q in answers for ag in q for a in ag)
        print(f"  answers that could not be extracted: {missing}")
        em = lambda p, g: float(p is not None and p == norm(g))
        single = [np.mean([em(ag[0], g) for ag in q]) for q, g in zip(answers, golds)]
        print("  Single agent (round 1)      EM %.1f +/- %.1f" % mean_se(single))
        if cfg["mode"] == "sample":
            v = [vote([ag[0] for ag in q]) for q in answers]
            by_type(v, golds, types)
            print(f"  Vote of {len(answers[0])} answers          EM %.1f +/- %.1f" % mean_se([em(p, g) for p, g in zip(v, golds)])
                  + "   F1 %.1f" % mean_se([f1(p, g) for p, g in zip(v, golds)])[0]
                  + "   contains-gold %.1f" % mean_se([cover(p, g) for p, g in zip(v, golds)])[0])
        else:
            for r in range(len(answers[0][0])):
                v = [vote([a[r] for a in q]) for q in answers]
                ag = [np.mean([em(a[r], g) for a in q]) for q, g in zip(answers, golds)]
                print(f"  Round {r + 1}: agents EM %.1f   vote EM %.1f   vote F1 %.1f   vote contains-gold %.1f"
                      % (mean_se(ag)[0], mean_se([em(p, g) for p, g in zip(v, golds)])[0],
                         mean_se([f1(p, g) for p, g in zip(v, golds)])[0],
                         mean_se([cover(p, g) for p, g in zip(v, golds)])[0]))
            v = [vote([a[-1] for a in q]) for q in answers]
            by_type(v, golds, types, first=[vote([a[0] for a in q]) for q in answers])
            print("  Debate (final vote)         EM %.1f +/- %.1f" % mean_se([em(p, g) for p, g in zip(v, golds)])
                  + "   F1 %.1f" % mean_se([f1(p, g) for p, g in zip(v, golds)])[0]
                  + "   contains-gold %.1f" % mean_se([cover(p, g) for p, g in zip(v, golds)])[0])
        print()


if __name__ == "__main__":
    task, files = sys.argv[1], sys.argv[2:]
    {"mmlu": mmlu, "bio-judge": judge, "bio": bio, "hotpot": hotpot}[task](files)
