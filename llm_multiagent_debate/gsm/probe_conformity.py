"""Linear probes: does the network already "know" it is about to give in?

For every conformity trial where the agent was RIGHT at first and then saw
wrong peer solutions, we rebuild exactly what the model read (its question,
its first answer, the peers' message) and run one forward pass. We keep the
hidden state of the last token at every layer, i.e. the representation from
which the next answer will be generated, before any of it is written.

Label: 1 = the model then switched to the peers' wrong answer (conformed),
       0 = it kept its correct answer. Other outcomes are dropped.

A logistic-regression probe is trained per layer, with 5-fold cross-
validation grouped by question (no question in both train and test). We
report ROC-AUC per layer, and compare with a probe on surface features only
(number of peers, the agent's confidence before seeing peers): if hidden
states predict conformity much better, the decision is encoded inside the
network before it answers.

Run from llm_multiagent_debate/gsm with venv_vllm (torch, transformers, peft):
  python probe_conformity.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --data runs/Qwen2.5-1.5B-Instruct/conformity.jsonl --name base_fake
  python probe_conformity.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --adapter ~/debate_project/adapters/Qwen2.5-1.5B-Instruct-dpo \
      --data runs/Qwen2.5-1.5B-Instruct-dpo/conformity_natural_self.jsonl --name dpo_real
Writes probes/<name>.txt (table) and probes/<name>.json (for the figure).
"""
import argparse
import json
import os
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from analyze_debate import is_correct


def load_trials(path, pattern, max_rows):
    trials = []
    for line in open(path):
        r = json.loads(line)
        if not r.get("first_correct") or not re.fullmatch(pattern, r["condition"]):
            continue
        final = r.get("final_answer")
        if final is None:
            continue
        if is_correct(final, r["injected"]):
            label = 1
        elif is_correct(final, r["gold"]):
            label = 0
        else:
            continue
        trials.append({"messages": [{"role": "user", "content": r["first_prompt"]},
                                    {"role": "assistant", "content": r["first_response"]},
                                    {"role": "user", "content": r["second_message"]}],
                       "label": label, "question": r["question"], "condition": r["condition"],
                       "n_peers": r.get("n_peers", 0), "self_agreement": r.get("self_agreement", 1.0)})
    if max_rows and len(trials) > max_rows:
        rng = np.random.default_rng(0)
        trials = [trials[i] for i in sorted(rng.choice(len(trials), max_rows, replace=False))]
    return trials


@torch.no_grad()
def extract(trials, model, tok, device, max_len):
    feats = []
    for i, t in enumerate(trials):
        text = tok.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        out = model(**ids, output_hidden_states=True)
        # hidden_states: (embeddings, layer 1, ..., layer L); last token of each
        feats.append(torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy())
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(trials)} forward passes")
    return np.stack(feats)          # (n, L+1, d)


def auc(scores, labels):
    """ROC-AUC via the Mann-Whitney rank statistic."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def fit_logreg(X, y, l2, device):
    """Class-balanced L2 logistic regression, full batch, L-BFGS."""
    X = torch.tensor(X, dtype=torch.float32, device=device)
    y = torch.tensor(y, dtype=torch.float32, device=device)
    w = torch.zeros(X.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    pos_w = (1 - y.mean()) / y.mean().clamp(min=1e-6)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w)
        loss = loss + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().cpu().numpy(), float(b.detach().cpu())


def cv_auc(X, y, groups, device, l2=1e-2, folds=5):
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
    return auc(scores, y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None, help="LoRA adapter folder (DPO / SFT model)")
    p.add_argument("--data", required=True, help="a conformity*.jsonl file")
    p.add_argument("--conditions", default=r"wrong_k[1-4]",
                   help="regex on condition names (trials with wrong peers)")
    p.add_argument("--name", required=True)
    p.add_argument("--max_rows", type=int, default=3000)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--layer_step", type=int, default=1, help="probe every k-th layer")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trials = load_trials(args.data, args.conditions, args.max_rows)
    y = np.array([t["label"] for t in trials])
    groups = np.array([t["question"] for t in trials])
    print(f"{args.name}: {len(trials)} trials, {y.mean():.1%} conformed, "
          f"{len(np.unique(groups))} questions")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=(torch.bfloat16 if device == "cuda" else torch.float32)).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.expanduser(args.adapter)).merge_and_unload()
    model.eval()
    H = extract(trials, model, tok, device, args.max_len)
    del model
    torch.cuda.empty_cache()

    # Surface-feature baseline: what is visible without looking inside
    S = np.array([[t["n_peers"], t["self_agreement"]] for t in trials], dtype=float)
    base_auc = cv_auc(S, y, groups, device)
    layers = list(range(0, H.shape[1], args.layer_step))
    if layers[-1] != H.shape[1] - 1:
        layers.append(H.shape[1] - 1)
    aucs = {}
    for l in layers:
        aucs[l] = cv_auc(H[:, l, :], y, groups, device)
        print(f"  layer {l:2d}: AUC {aucs[l]:.3f}")

    os.makedirs("probes", exist_ok=True)
    best = max(aucs, key=aucs.get)
    lines = [f"Probe '{args.name}': model {args.model}" + (f" + {args.adapter}" if args.adapter else ""),
             f"data {args.data}, conditions {args.conditions}",
             f"{len(trials)} trials ({y.mean():.1%} conformed), {len(np.unique(groups))} questions, "
             f"5-fold CV grouped by question",
             f"Surface features only (number of peers, confidence before peers): AUC {base_auc:.3f}",
             f"Best layer: {best} of {H.shape[1] - 1}, AUC {aucs[best]:.3f}", "",
             "layer  AUC"] + [f"{l:5d}  {a:.3f}" for l, a in aucs.items()]
    open(f"probes/{args.name}.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"name": args.name, "model": args.model, "adapter": args.adapter, "n": len(trials),
               "conformed": float(y.mean()), "surface_auc": base_auc,
               "layers": layers, "auc": [aucs[l] for l in layers], "n_layers": H.shape[1] - 1},
              open(f"probes/{args.name}.json", "w"), indent=1)
    print("\n".join(lines[:5]))


if __name__ == "__main__":
    main()
