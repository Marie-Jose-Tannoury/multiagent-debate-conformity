"""Training data for Multiagent Finetuning (Subramaniam et al., ICLR 2025).

  python build_maft_data.py runs/Qwen2.5-1.5B-Instruct/train_debate_a3_r4.json --out runs/Qwen2.5-1.5B-Instruct/maft

From debates on GSM8K TRAINING questions (3 agents), as in the paper, with no
ground truth: the target answer is the MAJORITY of the last round.
For every agent i (each agent gets its own data, so the agents specialise):
  gen_i     round-1 answer of agent i, kept when it agrees with the final majority
  critic_i  round-2 answer of agent i (it has read the others), kept when it agrees
            with the final majority. Two kinds, mixed as in the paper:
              corrected  agent i was wrong in round 1 and moved to the majority
              kept       agent i was already right and stayed
            All 'corrected' examples are kept, plus as many 'kept' ones
            (--kept_ratio) so the critic does not learn only to stay put.
Format: the DPO/SFT format already used by train_sft.py
  {"prompt": [messages], "chosen": [assistant message]}
"""
import argparse
import json
import os
import random

from analyze_debate import extract_answer, ground_truth, is_correct, majority


def main():
    p = argparse.ArgumentParser()
    p.add_argument("debates")
    p.add_argument("--out", required=True)
    p.add_argument("--kept_ratio", type=float, default=1.0, help="'kept' per 'corrected' critic example")
    p.add_argument("--eval_frac", type=float, default=0.05)
    args = p.parse_args()
    random.seed(0)

    data = json.load(open(args.debates))
    n_agents = len(next(iter(data.values()))[0])
    gen = {i: [] for i in range(n_agents)}
    corrected = {i: [] for i in range(n_agents)}
    kept = {i: [] for i in range(n_agents)}
    maj_ok = n_q = 0
    for q, (contexts, answer_text) in data.items():
        answers = [[extract_answer(m["content"]) for m in ctx if m["role"] == "assistant"] for ctx in contexts]
        if any(len(a) < 2 for a in answers):
            continue
        target = majority([a[-1] for a in answers])
        if target is None:
            continue
        n_q += 1
        maj_ok += is_correct(target, ground_truth(answer_text))
        for i, ctx in enumerate(contexts):
            asst = [k for k, m in enumerate(ctx) if m["role"] == "assistant"]
            r1, r2 = asst[0], asst[1]
            if is_correct(answers[i][0], target):
                gen[i].append({"prompt": ctx[:r1], "chosen": [ctx[r1]]})
            if is_correct(answers[i][1], target):
                item = {"prompt": ctx[:r2], "chosen": [ctx[r2]]}
                (kept if is_correct(answers[i][0], target) else corrected)[i].append(item)

    print(f"{n_q} debates; final majority correct on {100 * maj_ok / max(n_q, 1):.1f}% (not used: no ground truth, as in the paper)")
    for i in range(n_agents):
        random.shuffle(kept[i])
        k = int(round(len(corrected[i]) * args.kept_ratio)) or len(kept[i])
        critic = corrected[i] + kept[i][:k]
        for name, items in [(f"gen_{i + 1}", gen[i]), (f"critic_{i + 1}", critic)]:
            random.shuffle(items)
            n_eval = max(1, int(len(items) * args.eval_frac))
            d = os.path.join(args.out, name)
            os.makedirs(d, exist_ok=True)
            for split, part in [("eval", items[:n_eval]), ("train", items[n_eval:])]:
                with open(os.path.join(d, f"{split}.jsonl"), "w") as f:
                    for it in part:
                        f.write(json.dumps(it) + "\n")
            extra = (f"  ({len(corrected[i])} corrected + {min(k, len(kept[i]))} kept)"
                     if name.startswith("critic") else "")
            print(f"  {name}: {len(items) - n_eval} train / {n_eval} eval{extra}")


if __name__ == "__main__":
    main()
