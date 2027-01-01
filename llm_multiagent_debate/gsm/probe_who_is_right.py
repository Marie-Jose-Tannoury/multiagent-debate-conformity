"""Does the network know who is right when it disagrees with a peer?

Two kinds of conformity trials, both with ONE peer that disagrees with the agent:
  wrong_k1    the agent was right, the peer defends a wrong answer
  correct_k1  the agent was wrong, the peer gives the correct answer
Label = 1 if the agent's own first answer is the correct one (so the peer is wrong).

For every trial we rebuild exactly what the model read and take the hidden state
of the last token at two places, in one forward pass:
  before  end of the agent's first answer (it has not seen the peer yet)
  after   end of the peer's message (just before it writes its new answer)
A logistic-regression probe per layer, 5-fold CV grouped by question, gives an
AUC. "before" measures whether the model knows if its own answer is right;
"after" whether it still knows once it has read the disagreeing peer.

Then, on the wrong_k1 trials (agent right, peer wrong), we look at the trials
where the agent CONFORMED: if the probe (out-of-fold, best "after" layer) still
says "the agent is right" for many of them, the model represents the correct
answer internally but follows the peer anyway.

Run from llm_multiagent_debate/gsm with venv_vllm:
  python probe_who_is_right.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --data runs/Qwen2.5-1.5B-Instruct/conformity_natural_self.jsonl --name right_base_real
Writes probes/<name>.txt and probes/<name>.json.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from analyze_debate import is_correct
from probe_conformity import auc, fit_logreg


def load_trials(path, max_rows):
    trials = []
    for line in open(path):
        r = json.loads(line)
        cond, first_ok = r["condition"], bool(r.get("first_correct"))
        if not ((cond == "wrong_k1" and first_ok) or (cond == "correct_k1" and not first_ok)):
            continue
        final = r.get("final_answer")
        if cond == "wrong_k1":
            outcome = ("conformed" if final is not None and is_correct(final, r["injected"]) else
                       "kept" if final is not None and is_correct(final, r["gold"]) else "other")
        else:
            outcome = ("accepted" if final is not None and is_correct(final, r["gold"]) else "rejected")
        trials.append({"messages": [{"role": "user", "content": r["first_prompt"]},
                                    {"role": "assistant", "content": r["first_response"]},
                                    {"role": "user", "content": r["second_message"]}],
                       "label": int(first_ok), "question": r["question"], "condition": cond,
                       "outcome": outcome})
    if max_rows and len(trials) > max_rows:
        rng = np.random.default_rng(0)
        trials = [trials[i] for i in sorted(rng.choice(len(trials), max_rows, replace=False))]
    return trials


@torch.no_grad()
def extract(trials, model, tok, device, max_len):
    before, after = [], []
    for i, t in enumerate(trials):
        full = tok.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True)
        prefix = tok.apply_chat_template(t["messages"][:2], tokenize=False)
        ids = tok(full, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        n_prefix = len(tok(prefix, truncation=True, max_length=max_len)["input_ids"])
        pos = min(n_prefix, ids["input_ids"].shape[1]) - 1
        out = model(**ids, output_hidden_states=True)
        before.append(torch.stack([h[0, pos] for h in out.hidden_states]).float().cpu().numpy())
        after.append(torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy())
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(trials)} forward passes", flush=True)
    return np.stack(before), np.stack(after)


def cv_scores(X, y, groups, device, l2=1e-2, folds=5):
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    scores = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        w, b = fit_logreg((X[tr] - mu) / sd, y[tr], l2, device)
        scores[te] = ((X[te] - mu) / sd) @ w + b
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--max_rows", type=int, default=800)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--layer_step", type=int, default=2)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trials = load_trials(args.data, args.max_rows)
    y = np.array([t["label"] for t in trials])
    groups = np.array([t["question"] for t in trials])
    print(f"{args.name}: {len(trials)} trials ({int(y.sum())} agent right / {int((1 - y).sum())} peer right), "
          f"{len(np.unique(groups))} questions", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.expanduser(args.adapter)).merge_and_unload()
    model.eval()
    Hb, Ha = extract(trials, model, tok, device, args.max_len)
    del model

    n_layers = Ha.shape[1]
    layers = list(range(0, n_layers, args.layer_step))
    if layers[-1] != n_layers - 1:
        layers.append(n_layers - 1)
    res = {"before": {}, "after": {}}
    best_scores = None
    for pos, H in [("before", Hb), ("after", Ha)]:
        for l in layers:
            s = cv_scores(H[:, l, :], y, groups, device)
            res[pos][l] = auc(s, y)
            print(f"  {pos:6s} layer {l:2d}: AUC {res[pos][l]:.3f}", flush=True)
    best_after = max(res["after"], key=res["after"].get)
    best_before = max(res["before"], key=res["before"].get)
    s = cv_scores(Ha[:, best_after, :], y, groups, device)

    # "knows but conforms": agent right, peer wrong, agent switched
    out = np.array([t["outcome"] for t in trials])
    says_right = s > 0
    lines = [f"Probe '{args.name}': model {args.model}" + (f" + {args.adapter}" if args.adapter else ""),
             f"data {args.data}: wrong_k1 (agent right) vs correct_k1 (agent wrong), one disagreeing peer",
             f"{len(trials)} trials ({int(y.sum())} agent right), {len(np.unique(groups))} questions, "
             f"5-fold CV grouped by question",
             f"Before reading the peer: best layer {best_before}, AUC {res['before'][best_before]:.3f}",
             f"After reading the peer:  best layer {best_after}, AUC {res['after'][best_after]:.3f}", ""]
    for o in ["kept", "conformed", "other", "accepted", "rejected"]:
        m = out == o
        if m.sum():
            lines.append(f"  {o:9s} n={int(m.sum()):4d}   probe says 'agent is right' on {100 * says_right[m].mean():5.1f}%")
    lines += ["", "  (agent right: kept / conformed / other; agent wrong: accepted / rejected the correct peer)", "",
              "layer  AUC_before  AUC_after"] + [f"{l:5d}  {res['before'][l]:10.3f}  {res['after'][l]:9.3f}" for l in layers]
    os.makedirs("probes", exist_ok=True)
    open(f"probes/{args.name}.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"name": args.name, "layers": layers, "auc_before": [res["before"][l] for l in layers],
               "auc_after": [res["after"][l] for l in layers], "n": len(trials),
               "knows_but_conforms": float(says_right[out == "conformed"].mean()) if (out == "conformed").any() else None,
               "kept_says_right": float(says_right[out == "kept"].mean()) if (out == "kept").any() else None},
              open(f"probes/{args.name}.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
