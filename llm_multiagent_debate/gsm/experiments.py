"""Configurable multi-agent debate experiments on GSM8K.

Uses the paper's exact prompts, read straight from gen_gsm.py (its functions
and its initial prompt), so results stay comparable with the original code.
Two differences from gen_gsm.py, both for speed and robustness only:
  - questions are processed in parallel (vLLM batches the requests),
  - each answer is capped at --max_tokens and API errors are recorded instead
    of crashing the run.

Output files use the same format as gen_gsm.py, so analyze_debate.py reads
them directly.

Modes
  debate : N agents, R rounds (agents=1 gives the paper's reflection baseline,
           since construct_message then asks the agent to double-check itself)
  sample : N independent answers per question, no discussion, for the
           compute-matched majority-vote baseline

Examples (from llm_multiagent_debate/gsm, venv_debate active, server running):
  python experiments.py --mode debate --agents 3 --rounds 4 --out runs/debate_a3_r4.json
  python experiments.py --mode sample --agents 12 --out runs/sample_12.json
  python experiments.py --agents 3 --rounds 4 --prompt stubborn --out runs/stubborn.json
  python experiments.py --agents 3 --rounds 4 \
      --mix "qwen@http://localhost:8000/v1,phi@http://localhost:8001/v1,qwen@http://localhost:8000/v1" \
      --out runs/mixed.json
"""
import argparse
import ast
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import openai
from tqdm import tqdm

openai.api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
openai.api_key = "EMPTY"

HERE = os.path.dirname(os.path.abspath(__file__))


def load_paper_code(path=os.path.join(HERE, "gen_gsm.py")):
    """Return the paper's helper functions and initial prompt template.

    Only the function definitions of gen_gsm.py are executed (not its main
    loop), and the initial prompt is read from the string literal that starts
    with 'Can you solve the following math problem'.
    """
    tree = ast.parse(open(path).read())
    namespace = {}
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=defs, type_ignores=[]), path, "exec"), namespace)

    template = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and node.value.startswith("Can you solve the following math problem"):
            template = node.value
            break
    if template is None:
        raise RuntimeError("Initial prompt not found in gen_gsm.py")
    return namespace, template


PAPER, INITIAL_PROMPT = load_paper_code()
construct_message = PAPER["construct_message"]
read_jsonl = PAPER["read_jsonl"]

# Our "stubborn" variant (the paper's claim that prompts encouraging agents to
# keep their answers help). Added after the paper's own debate message.
STUBBORN_SUFFIX = (
    "\n\nTreat the other solutions only as additional information. Re-check "
    "your own reasoning carefully. Keep your answer if you still believe it is "
    "correct, and change it only if the other solutions show a clear mistake "
    "in your reasoning."
)


def debate_message(others, question, idx, prompt="paper"):
    """The paper's debate message, optionally with the stubborn instruction.

    With no other agents, the paper's "double check" message is used as is.
    """
    message = construct_message(others, question, idx)
    if prompt == "stubborn" and others:
        message = {"role": message["role"], "content": message["content"] + STUBBORN_SUFFIX}
    return message


def chat(messages, args, model=None, api_base=None):
    """One model call; returns the assistant message (or an error marker).

    model / api_base override the defaults, for debates mixing models served
    by different vLLM servers.
    """
    extra = {"api_base": api_base} if api_base else {}
    try:
        completion = openai.ChatCompletion.create(
            model=model or args.model, messages=messages, n=1,
            temperature=args.temperature, max_tokens=args.max_tokens, **extra)
        content = completion["choices"][0]["message"]["content"]
    except Exception as e:  # keep the run going; the analysis counts these as missing
        content = f"[API ERROR] {e}"
    return {"role": "assistant", "content": content}


def run_debate(question, args):
    """The paper's debate loop for one question (same structure as gen_gsm.py)."""
    first = {"role": "user", "content": INITIAL_PROMPT.format(question)}
    contexts = [[dict(first)] for _ in range(args.agents)]
    for rnd in range(args.rounds):
        for i, context in enumerate(contexts):
            if rnd != 0:
                others = contexts[:i] + contexts[i + 1:]
                context.append(debate_message(others, question, 2 * rnd - 1, args.prompt))
            model, api_base = args.agent_models[i] if args.agent_models else (None, None)
            if args.round_models:   # Multiagent Finetuning: generator in round 1, critic after
                model = args.round_models[0 if rnd == 0 else 1][i]
            context.append(chat(context, args, model, api_base))
    return contexts


def parse_mix(mix, n_agents):
    """'nameA@urlA,nameB@urlB,...' -> one (model, api_base) per agent."""
    if not mix:
        return None
    pairs = [tuple(item.split("@", 1)) for item in mix.split(",")]
    if len(pairs) != n_agents:
        raise ValueError(f"--mix lists {len(pairs)} agents but --agents is {n_agents}")
    return pairs


def run_samples(question, args):
    """N independent single answers (no discussion)."""
    first = {"role": "user", "content": INITIAL_PROMPT.format(question)}
    models = args.sample_models or [None]   # cycle over several models (e.g. the 3 generators)
    out = []
    for k in range(args.agents):
        m = models[k % len(models)]
        model, api_base = m.split("@", 1) if m and "@" in m else (m, None)   # 'name@url' for mixed teams
        out.append([dict(first), chat([first], args, model, api_base)])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["debate", "sample"], default="debate")
    p.add_argument("--agents", type=int, default=3)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--n_questions", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--model", default="debate-model")
    p.add_argument("--prompt", choices=["paper", "stubborn"], default="paper")
    p.add_argument("--mix", default="",
                   help="per-agent models for mixed debates: 'name@url,name@url,...'")
    p.add_argument("--round_models", default="",
                   help="per-agent models for round 1 and later rounds: 'g1,g2,g3;c1,c2,c3'")
    p.add_argument("--sample_models", default="",
                   help="sample mode: models to cycle over, e.g. 'g1,g2,g3' or 'qwen@url,phi@url'")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--data", default=os.path.join(
        HERE, "../../grade-school-math/grade_school_math/data/test.jsonl"))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.agent_models = parse_mix(args.mix, args.agents)
    args.round_models = [r.split(",") for r in args.round_models.split(";")] if args.round_models else None
    if args.round_models and any(len(r) != args.agents for r in args.round_models):
        raise ValueError("--round_models needs one model per agent for both parts")
    args.sample_models = args.sample_models.split(",") if args.sample_models else None

    # Same question selection as the paper: seed 0, shuffle, take the first N.
    random.seed(args.seed)
    questions = read_jsonl(args.data)
    random.shuffle(questions)
    questions = questions[:args.n_questions]

    run_one = run_debate if args.mode == "debate" else run_samples
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        contexts = list(tqdm(pool.map(lambda d: run_one(d["question"], args), questions),
                             total=len(questions), desc=os.path.basename(args.out)))

    results = {d["question"]: (c, d["answer"]) for d, c in zip(questions, contexts)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f)
    with open(args.out.replace(".json", "_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Saved {len(results)} questions to {args.out}")


if __name__ == "__main__":
    main()
