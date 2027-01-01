"""Debate vs. compute-matched baselines on two non-math tasks of the paper.

  mmlu : multiple-choice questions (cais/mmlu, all subjects). Answers can be
         voted on, as for GSM8K.
  bio  : bullet-point biographies of computer scientists (the paper's
         biography/article.json). Free text: there is no exact-match vote, so
         the compute-matched baseline is Universal Self-Consistency (USC, Chen
         et al. 2023): sample 12 biographies, then ask the model which one is
         the most consistent with the others.

Prompts are the paper's, read from mmlu/gen_mmlu.py and
biography/gen_conversation.py (their construct_message functions); the
initial prompts are copied from the same files.

Modes
  debate : N agents, R rounds (agents=1 = the paper's self-reflection baseline)
  sample : N independent answers, no discussion
  usc    : (bio only) pick the most consistent of the answers in --samples

Output format = the paper's: {key: [agent_contexts, gold]}, so the paper's
own evaluation code can read it too.

Examples (from llm_multiagent_debate/beyond, venv_debate active, server up):
  python beyond_math.py --task mmlu --mode debate --agents 3 --rounds 4 --out runs/X-mmlu/debate_a3_r4.json
  python beyond_math.py --task mmlu --mode sample --agents 12 --out runs/X-mmlu/sample_12.json
  python beyond_math.py --task bio --mode sample --agents 12 --out runs/X-bio/sample_12.json
  python beyond_math.py --task bio --mode usc --samples runs/X-bio/sample_12.json --out runs/X-bio/usc_12.json
"""
import argparse
import ast
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

import openai
from tqdm import tqdm

openai.api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
openai.api_key = "EMPTY"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def load_functions(path):
    """Execute only the function definitions (and imports) of a paper script."""
    tree = ast.parse(open(path).read())
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    return ns


MMLU_CODE = load_functions(os.path.join(REPO, "mmlu", "gen_mmlu.py"))
BIO_CODE = load_functions(os.path.join(REPO, "biography", "gen_conversation.py"))

# Initial prompts, copied from the paper's scripts
MMLU_PROMPT = ("Can you answer the following question as accurately as possible? {}: "
               "A) {}, B) {}, C) {}, D) {} Explain your answer, putting the answer in "
               "the form (X) at the end of your response.")
BIO_PROMPT = ("Give a bullet point biography of {} highlighting their contributions and "
              "achievements as a computer scientist, with each fact separated with a new "
              "line character. ")
# Universal Self-Consistency selection prompt (Chen et al., 2023)
USC_PROMPT = ("I have generated the following bullet point biographies of {}:\n\n{}\n\n"
              "Evaluate these biographies. Select the most consistent biography based on "
              "majority consensus. Start your answer with \"The most consistent biography "
              "is Biography X\" (without quotes).")


def chat(messages, args, temperature=None, max_tokens=None):
    try:
        out = openai.ChatCompletion.create(
            model=args.model, messages=messages, n=1,
            temperature=args.temperature if temperature is None else temperature,
            max_tokens=max_tokens or args.max_tokens)
        content = out["choices"][0]["message"]["content"]
    except Exception as e:  # keep going; counted as missing in the analysis
        content = f"[API ERROR] {e}"
    return {"role": "assistant", "content": content}


# ---------------------------------------------------------------- items
def load_items(args):
    """Return a list of (key, first_prompt, gold, extra)."""
    random.seed(args.seed)
    if args.task == "mmlu":
        rows = [json.loads(l) for l in open(args.data or os.path.join(HERE, "data", "mmlu_test.jsonl"))]
        random.shuffle(rows)
        rows = rows[:args.n_questions]
        items = []
        for r in rows:
            prompt = MMLU_PROMPT.format(r["question"], *r["choices"])
            items.append((prompt, prompt, r["answer"], {"subject": r["subject"]}))
        return items
    # bio: same selection as the paper (sorted names, seed 1, shuffle)
    data = json.load(open(args.data or os.path.join(REPO, "biography", "article.json")))
    people = sorted(BIO_CODE["filter_people"](p) for p in data)
    random.seed(1)
    random.shuffle(people)
    people = people[:args.n_questions]
    gold = {BIO_CODE["filter_people"](k): v for k, v in data.items()}
    return [(p, BIO_PROMPT.format(p), gold[p], {"person": p}) for p in people]


# ---------------------------------------------------------------- modes
def debate_message(task, others, item, idx, rnd, rounds):
    key, _, _, extra = item
    if task == "mmlu":
        return MMLU_CODE["construct_message"](others, key, idx)
    final = rnd == rounds - 1
    return BIO_CODE["construct_message"](others, idx, person=extra["person"], final=final)


def run_debate(item, args):
    first = {"role": "user", "content": item[1]}
    contexts = [[dict(first)] for _ in range(args.agents)]
    for rnd in range(args.rounds):
        for i, ctx in enumerate(contexts):
            if rnd != 0:
                others = contexts[:i] + contexts[i + 1:]
                ctx.append(debate_message(args.task, others, item, 2 * rnd - 1, rnd, args.rounds))
            ctx.append(chat(ctx, args))
    return contexts


def run_samples(item, args):
    first = {"role": "user", "content": item[1]}
    return [[dict(first), chat([first], args)] for _ in range(args.agents)]


def run_usc(item, samples, args):
    """Give the model the sampled biographies; keep the one it picks."""
    contexts = samples[item[0]][0]
    bios = [c[-1]["content"] for c in contexts]
    listing = "\n\n".join(f"Biography {i}:\n{b}" for i, b in enumerate(bios))
    msg = [{"role": "user", "content": USC_PROMPT.format(item[0], listing)}]
    reply = chat(msg, args, temperature=0.0, max_tokens=64)
    m = re.search(r"Biography\s*(\d+)", reply["content"])
    pick = int(m.group(1)) if m and int(m.group(1)) < len(bios) else 0
    # Stored like a one-agent run: the chosen biography is the final message.
    return [[{"role": "user", "content": item[1]}, {"role": "assistant", "content": bios[pick]},
             {"role": "selection", "content": reply["content"], "pick": pick}]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["mmlu", "bio"], required=True)
    p.add_argument("--mode", choices=["debate", "sample", "usc"], default="debate")
    p.add_argument("--agents", type=int, default=3)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--n_questions", type=int, default=None, help="default: 500 (mmlu), 100 (bio)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--model", default="debate-model")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--data", default=None)
    p.add_argument("--samples", default=None, help="usc mode: the sample_12 file to select from")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.n_questions is None:
        args.n_questions = 500 if args.task == "mmlu" else 100
    if args.mode == "usc" and (args.task != "bio" or not args.samples):
        p.error("usc mode needs --task bio and --samples")

    items = load_items(args)
    if args.mode == "debate":
        fn = lambda it: run_debate(it, args)
    elif args.mode == "sample":
        fn = lambda it: run_samples(it, args)
    else:
        samples = json.load(open(args.samples))
        items = [it for it in items if it[0] in samples]
        fn = lambda it: run_usc(it, samples, args)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        contexts = list(tqdm(pool.map(fn, items), total=len(items), desc=os.path.basename(args.out)))

    results = {it[0]: (c, it[2]) for it, c in zip(items, contexts)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"))
    json.dump(vars(args), open(args.out.replace(".json", "_config.json"), "w"), indent=2)
    print(f"Saved {len(results)} items to {args.out}")


if __name__ == "__main__":
    main()
