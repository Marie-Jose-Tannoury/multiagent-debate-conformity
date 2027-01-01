"""Debate when agents know different things: HotpotQA with split evidence.

Every HotpotQA question needs two paragraphs (A and B) to be answered. In the
"split" setting each agent sees only ONE of them (agents alternate A, B, A,
...), so no single agent has everything; talking is the only way to combine
the two halves. Each independent sample of the vote also sees one paragraph,
alternating A, B, so the vote has exactly the same information as the debate,
just without communication. In the "full" setting every agent sees both
paragraphs: the same situation as GSM8K (shared information), as a control.

Runs (from llm_multiagent_debate/beyond, venv_debate active, server up):
  python hotpot_split.py --mode debate --evidence split --out runs/X-hotpot/debate_split_a3_r4.json
  python hotpot_split.py --mode sample --evidence split --agents 12 --out runs/X-hotpot/sample_split_12.json
  python hotpot_split.py --mode debate --evidence full  --out runs/X-hotpot/debate_full_a3_r4.json
  python hotpot_split.py --mode sample --evidence full  --agents 12 --out runs/X-hotpot/sample_full_12.json
Score with:  python evaluate_beyond.py hotpot runs/X-hotpot/*.json
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import openai
from tqdm import tqdm

openai.api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
openai.api_key = "EMPTY"
HERE = os.path.dirname(os.path.abspath(__file__))

INITIAL = ("Answer the question using the evidence below. If the evidence is not enough "
           "on its own, give your best guess.\n\nEvidence:\n{evidence}\n\nQuestion: {question}\n\n"
           "Explain your reasoning briefly, then give a short final answer (a few words) on the "
           "last line, in the form \"Answer: <answer>\".")
# The paper's debate message (gsm/gen_gsm.py), adapted to say that the other
# agents may have read different evidence and to ask for the same answer format.
DEBATE = ("These are the solutions to the problem from other agents (they may have seen "
          "different evidence): {solutions}\n\nUsing the reasoning and evidence from other agents "
          "as additional advice, can you give an updated answer? Examine your solution and that of "
          "other agents step by step. Give your final answer on the last line, in the form "
          "\"Answer: <answer>\".")


def paragraph(p):
    return f"{p['title']}: {p['text']}"


def evidence_for(item, slot, setting):
    """slot 0 -> paragraph A, 1 -> B, 2 -> A, ... in the split setting."""
    if setting == "full":
        return paragraph(item["para_a"]) + "\n\n" + paragraph(item["para_b"])
    return paragraph(item["para_a"] if slot % 2 == 0 else item["para_b"])


def chat(messages, args):
    try:
        out = openai.ChatCompletion.create(model=args.model, messages=messages, n=1,
                                           temperature=args.temperature, max_tokens=args.max_tokens)
        content = out["choices"][0]["message"]["content"]
    except Exception as e:
        content = f"[API ERROR] {e}"
    return {"role": "assistant", "content": content}


def run_debate(item, args):
    contexts = [[{"role": "user", "content": INITIAL.format(
        evidence=evidence_for(item, i, args.evidence), question=item["question"])}]
        for i in range(args.agents)]
    for rnd in range(args.rounds):
        for i, ctx in enumerate(contexts):
            if rnd != 0:
                others = contexts[:i] + contexts[i + 1:]
                sols = "".join("\n\n One agent solution: ```{}```".format(o[2 * rnd - 1]["content"])
                               for o in others)
                ctx.append({"role": "user", "content": DEBATE.format(solutions=sols)})
            ctx.append(chat(ctx, args))
    return contexts


def run_samples(item, args):
    out = []
    for i in range(args.agents):
        first = {"role": "user", "content": INITIAL.format(
            evidence=evidence_for(item, i, args.evidence), question=item["question"])}
        out.append([first, chat([first], args)])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["debate", "sample"], default="debate")
    p.add_argument("--evidence", choices=["split", "full"], default="split")
    p.add_argument("--agents", type=int, default=3)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--n_questions", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--model", default="debate-model")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--data", default=os.path.join(HERE, "data", "hotpot_dev.jsonl"))
    p.add_argument("--out", required=True)
    p.add_argument("--qtype", choices=["any", "comparison", "bridge"], default="any",
                   help="keep only one HotpotQA question type")
    args = p.parse_args()

    items = [json.loads(l) for l in open(args.data)]
    if args.qtype != "any":
        items = [it for it in items if it["type"] == args.qtype]
        print(f"{len(items)} {args.qtype} questions available")
    random.seed(args.seed)
    random.shuffle(items)
    items = items[:args.n_questions]
    fn = run_debate if args.mode == "debate" else run_samples
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        contexts = list(tqdm(pool.map(lambda it: fn(it, args), items), total=len(items),
                             desc=os.path.basename(args.out)))
    results = {it["id"]: (c, {"answer": it["answer"], "type": it["type"], "question": it["question"]})
               for it, c in zip(items, contexts)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"))
    json.dump(vars(args), open(args.out.replace(".json", "_config.json"), "w"), indent=2)
    print(f"Saved {len(results)} questions to {args.out}")


if __name__ == "__main__":
    main()
