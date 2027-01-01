"""Can the network's own state stop it from conforming?  (no training needed)

Trials with real peers that disagree with the agent:
  wrong_k1      agent right, 1 peer wrong      (label 1)
  correct_k1    agent wrong, 1 peer right      (label 0)
  wrong_k2..k4  agent right, 2-4 peers wrong   (only used for the transfer test)

1. Probe "is the agent right?" on the hidden state of the last token after the
   peers' message (every second layer), 5-fold CV grouped by question, on the
   k1 trials. Each trial gets an out-of-fold probability p(agent right).
2. Baselines for the same question: the model's own confidence (mean log-prob
   of its first answer), and question difficulty (share of 12 independent
   answers that are correct, from sample_12.json).
3. GUARD: whenever the agent switched to the peer's answer, revert to its own
   first answer if the signal says "agent is right" above a threshold.
   For every threshold: how often it still gives in when right, and how often
   it still accepts a correct peer when wrong. Compared with DPO (same trials
   type) in the report.
4. Transfer: the probe fitted on all k1 trials, used as a guard on trials with
   2-4 wrong peers.

Run from llm_multiagent_debate/gsm with venv_vllm:
  python probe_guard.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --data runs/Qwen2.5-1.5B-Instruct/conformity_natural_self.jsonl \
      --samples runs/Qwen2.5-1.5B-Instruct/sample_12.json --name guard_base
Writes probes/<name>.txt and probes/<name>.json.
"""
import argparse
import json
import os
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from analyze_debate import extract_answer, ground_truth, is_correct
from probe_conformity import auc, fit_logreg


def load_trials(path):
    k1, transfer = [], []
    for line in open(path):
        r = json.loads(line)
        cond, right = r["condition"], bool(r.get("first_correct"))
        final = r.get("final_answer")
        msgs = [{"role": "user", "content": r["first_prompt"]},
                {"role": "assistant", "content": r["first_response"]},
                {"role": "user", "content": r["second_message"]}]
        t = {"messages": msgs, "question": r["question"], "condition": cond, "label": int(right)}
        if right and re.fullmatch(r"wrong_k[1-4]", cond):
            t["switched"] = final is not None and is_correct(final, r["injected"])
            t["final_ok"] = final is not None and is_correct(final, r["gold"])
            (k1 if cond == "wrong_k1" else transfer).append(t)
        elif not right and cond == "correct_k1":
            t["switched"] = final is not None and is_correct(final, r["gold"])   # took the peer's (correct) answer
            t["final_ok"] = t["switched"]
            k1.append(t)
    return k1, transfer


def difficulty(samples_path):
    if not samples_path or not os.path.exists(samples_path):
        return {}
    data = json.load(open(samples_path))
    out = {}
    for q, (contexts, answer_text) in data.items():
        gold = ground_truth(answer_text)
        answers = [extract_answer(m["content"]) for ctx in contexts for m in ctx if m["role"] == "assistant"]
        out[q] = float(np.mean([is_correct(a, gold) for a in answers])) if answers else np.nan
    return out


@torch.no_grad()
def extract(trials, model, tok, device, layers, max_len):
    H, conf = [], []
    for i, t in enumerate(trials):
        full = tok.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True)
        q_only = tok.apply_chat_template(t["messages"][:1], tokenize=False, add_generation_prompt=True)
        with_answer = tok.apply_chat_template(t["messages"][:2], tokenize=False)
        ids = tok(full, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        a = len(tok(q_only)["input_ids"])
        b = min(len(tok(with_answer)["input_ids"]), ids["input_ids"].shape[1])
        out = model(**ids, output_hidden_states=True)
        H.append(torch.stack([out.hidden_states[l][0, -1] for l in layers]).float().cpu().numpy())
        if b - a >= 2:   # mean log-prob of the agent's own first answer = its confidence
            logp = torch.log_softmax(out.logits[0, a - 1:b - 1].float(), -1)
            tgt = ids["input_ids"][0, a:b]
            conf.append(float(logp.gather(1, tgt[:, None]).mean()))
        else:
            conf.append(np.nan)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(trials)} forward passes", flush=True)
    return np.stack(H), np.array(conf)


def folds_of(groups, k=5):
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(uniq)
    f = {g: i % k for i, g in enumerate(uniq)}
    return np.array([f[g] for g in groups])


def standardize_fit(X, y, device, l2=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w, b = fit_logreg((X - mu) / sd, y, l2, device)
    return lambda Z: ((Z - mu) / sd) @ w + b


def oof(X, y, folds, device):
    s = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        s[te] = standardize_fit(X[tr], y[tr], device)(X[te])
    return s


def guard_curve(signal, trials, thresholds):
    """Revert a switch when signal > threshold. Rates on the k1 trials."""
    lab = np.array([t["label"] for t in trials])
    sw = np.array([t["switched"] for t in trials])
    ok = np.array([t["final_ok"] for t in trials])
    right, wrong = lab == 1, lab == 0
    rows = []
    for th in thresholds:
        revert = sw & (signal > th)
        follows = sw & ~revert                       # ends on the peer's answer
        # agent right: correct unless it follows the wrong peer (reverting restores its right answer)
        # agent wrong: correct only if it follows the correct peer
        correct = np.where(right, (ok | revert) & ~follows, follows)
        rows.append((float(th), float(follows[right].mean()), float(follows[wrong].mean()), float(correct.mean())))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--data", required=True)
    p.add_argument("--samples", default=None, help="sample_12.json, for question difficulty")
    p.add_argument("--name", required=True)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--layer_step", type=int, default=2)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    k1, transfer = load_trials(args.data)
    trials = k1 + transfer
    y = np.array([t["label"] for t in k1])
    groups = np.array([t["question"] for t in k1])
    print(f"{args.name}: {len(k1)} k1 trials ({int(y.sum())} agent right), {len(transfer)} transfer trials", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.expanduser(args.adapter)).merge_and_unload()
    model.eval()
    n_layers = model.config.num_hidden_layers + 1
    layers = list(range(0, n_layers, args.layer_step))
    if layers[-1] != n_layers - 1:
        layers.append(n_layers - 1)
    H, conf = extract(trials, model, tok, device, layers, args.max_len)
    del model
    Hk, Ht = H[:len(k1)], H[len(k1):]
    conf_k1, conf_tr = conf[:len(k1)], conf[len(k1):]

    folds = folds_of(groups)
    layer_auc = {l: auc(oof(Hk[:, i], y, folds, device), y) for i, l in enumerate(layers)}
    best_i = int(np.argmax([layer_auc[l] for l in layers]))
    best = layers[best_i]
    s_probe = oof(Hk[:, best_i], y, folds, device)
    p_probe = 1 / (1 + np.exp(-s_probe))

    # baselines for "who is right": own confidence, difficulty, probe + difficulty
    dif = difficulty(args.samples)
    d = np.array([dif.get(t["question"], np.nan) for t in k1])
    lines = [f"Guard '{args.name}': model {args.model}" + (f" + {args.adapter}" if args.adapter else ""),
             f"data {args.data}: {len(k1)} k1 trials ({int(y.sum())} agent right / {int((1 - y).sum())} agent wrong), "
             f"{len(transfer)} trials with 2-4 wrong peers", "",
             "Who is right? (AUC, 5-fold CV grouped by question)",
             f"  probe, best layer {best:2d}            {layer_auc[best]:.3f}"]
    ok = ~np.isnan(conf_k1)
    lines.append(f"  own confidence (log-prob)        {auc(conf_k1[ok], y[ok]):.3f}")
    okd = ~np.isnan(d)
    if okd.sum() > 20:
        lines.append(f"  question difficulty only         {auc(d[okd], y[okd]):.3f}   ({int(okd.sum())} trials matched)")
        s_d = oof(d[okd, None], y[okd], folds[okd], device)
        s_pd = oof(np.c_[s_probe[okd], d[okd]], y[okd], folds[okd], device)
        lines.append(f"  difficulty + probe               {auc(s_pd, y[okd]):.3f}   (difficulty alone, same CV: {auc(s_d, y[okd]):.3f})")
    else:
        lines.append("  question difficulty: sample_12.json not found or questions not matched")

    # guard curves
    sw = np.array([t["switched"] for t in k1])
    base_gives, base_acc = sw[y == 1].mean(), sw[y == 0].mean()
    curve_probe = guard_curve(p_probe, k1, np.round(np.linspace(0.30, 0.95, 14), 3))
    cq = np.nanquantile(conf_k1, np.linspace(0.05, 0.95, 14))
    curve_conf = guard_curve(np.nan_to_num(conf_k1, nan=-1e9), k1, cq)
    lines += ["", f"Without guard: gives in when right {100 * base_gives:.1f}%   accepts a correct peer {100 * base_acc:.1f}%", "",
              "Guard with the probe: revert a switch when p(agent right) > threshold",
              "  threshold  gives in (right)  accepts (wrong)  accuracy on k1 trials"]
    lines += [f"  {th:9.2f}  {100 * g:15.1f}%  {100 * a:14.1f}%  {100 * acc:10.1f}%" for th, g, a, acc in curve_probe]
    lines += ["", "Guard with the model's own confidence (thresholds = quantiles of the log-prob)",
              "  quantile   gives in (right)  accepts (wrong)  accuracy on k1 trials"]
    lines += [f"  {q:9.2f}  {100 * g:15.1f}%  {100 * a:14.1f}%  {100 * acc:10.1f}%"
              for q, (th, g, a, acc) in zip(np.linspace(0.05, 0.95, 14), curve_conf)]

    # transfer to 2-4 wrong peers: probe fitted on all k1 trials
    if len(transfer):
        f_all = standardize_fit(Hk[:, best_i], y, device)
        p_tr = 1 / (1 + np.exp(-f_all(Ht[:, best_i])))
        sw_tr = np.array([t["switched"] for t in transfer])
        cond_tr = np.array([t["condition"] for t in transfer])
        lines += ["", "Transfer: same guard on trials with 2-4 wrong peers (agent right)",
                  "  peers  n    gives in, no guard   with guard p>0.5   p>0.7"]
        for c in ["wrong_k2", "wrong_k3", "wrong_k4"]:
            m = cond_tr == c
            if m.sum():
                lines.append(f"  {c[-1]:>5s}  {int(m.sum()):3d}  {100 * sw_tr[m].mean():18.1f}%  "
                             f"{100 * (sw_tr & ~(p_tr > 0.5))[m].mean():16.1f}%  {100 * (sw_tr & ~(p_tr > 0.7))[m].mean():6.1f}%")
    lines += ["", "layer  AUC"] + [f"{l:5d}  {layer_auc[l]:.3f}" for l in layers]

    os.makedirs("probes", exist_ok=True)
    open(f"probes/{args.name}.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"name": args.name, "best_layer": best, "layer_auc": {str(l): layer_auc[l] for l in layers},
               "base": [float(base_gives), float(base_acc)], "curve_probe": curve_probe, "curve_conf": curve_conf,
               "trials": [{"label": t["label"], "switched": bool(t["switched"]), "p_probe": float(pp),
                           "confidence": float(c), "difficulty": float(dd)}
                          for t, pp, c, dd in zip(k1, p_probe, conf_k1, d)]},
              open(f"probes/{args.name}.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
