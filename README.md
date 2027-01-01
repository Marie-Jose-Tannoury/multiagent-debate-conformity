# Conformity in Multi-Agent LLM Debate

Deep Learning course project (CentraleSupélec, 2026–2027) by Marie-José Tannoury.

This project reproduces **Du et al., *Improving Factuality and Reasoning in
Language Models through Multiagent Debate* (ICML 2024)** with open models,
tests its claims against a **compute-matched majority vote**, and studies
**conformity**: when and why debating agents abandon correct answers to agree
with their peers, and whether training can remove it.

- Paper: https://arxiv.org/abs/2305.14325
- Original code (basis of `llm_multiagent_debate/`): https://github.com/composable-models/llm_multiagent_debate

## Main findings

| | Result |
|---|---|
| Debate vs. single agent | Debate is clearly better (all models, significant) |
| **Debate vs. a vote of 12 answers (same 12 calls)** | **The vote is as good or better everywhere**, at ~¼ of the tokens. Qwen 1.5B: 78.4 vs. 74.0 % (p = 0.02), replicated in a second run (77.4 vs. 71.6 %, p = 0.002); GSM-Hard: 60.0 vs. 56.4 % (p = 0.004) |
| Where debate loses | It overturns correct 2-to-1 majorities and does worse than more samples when agents disagree; it rescues a correct minority exactly as often as the vote (40 %) |
| Beyond math | Same on MMLU and biographies; on HotpotQA with evidence split between agents, debate only catches up with the vote |
| Mixed model families | Slight gain for debate, but a vote with the same model mix does as well or better |
| Why agents conform | Up to ~55 % of correct answers abandoned with 4 wrong peers; full arguments persuade, bare answers and claimed authority do not; real mistakes persuade more than fabricated ones |
| DPO fine-tuning against conformity | Halves conformity (48 → 26 %) but also lowers acceptance of correct peers (77 → 67 %); 7 variants (pair mixes, learning rate) all lie on the same trade-off |
| Linear probes on hidden states | They mostly encode question difficulty; whether an agent gives in is not predictable (AUC ≈ 0.5) |
| Probe-based guard (no training) | Reaches the same trade-off point as DPO |
| Multiagent Finetuning (Subramaniam et al., 2025), learned judge | Neither beats the vote |

All numbers come from the files in [`results/`](results/) (produced by `run_analyses.sh`).

## Overview

1. **Reproduction.** The paper's GSM8K debate, run with open models
   (Qwen2.5 1.5B/3B/7B-Instruct, Phi-3.5-mini-instruct) served locally with vLLM
   instead of `gpt-3.5-turbo`.
2. **Testing the paper's claims** on 500 GSM8K test questions: debate vs. single
   agent vs. self-reflection vs. a **vote at equal compute**; more agents (1–5)
   and rounds (up to 4); stubborn prompts; mixed model families and sizes;
   GSM-Hard, MMLU, biographies and HotpotQA with split evidence; paired
   significance tests and token costs.
3. **Controlled conformity experiments.** A target agent answers alone, then
   sees peer solutions whose answer, number, tone and source we control
   (15 conditions), with fabricated peers and with the model's own real mistakes.
4. **Fine-tuning against conformity.** DPO (LoRA) on preference pairs built from
   GSM8K *training* questions, with an SFT control and a sweep over pair mixes
   and learning rate.
5. **Inside the network.** Linear probes on hidden states, and a training-free
   guard that uses them.
6. **Training the society.** Multiagent Finetuning (a generator and a critic per
   agent) and a learned judge replacing the majority vote.

## Repository layout

```
setup_env.sh                  one-time setup (GSM8K, environments)
setup_train.sh                extra packages for fine-tuning
run_experiments.slurm         debate experiments (agents, rounds, voting, self-correction)
run_debate.slurm              paper's original script (gen_gsm.py + eval_gsm.py)
run_conformity.slurm          controlled conformity experiment (SPLIT=train for DPO data)
run_stubborn.slurm            debate + conformity with the stubborn prompt
run_mixed*.slurm              mixed-model debates and their compute-matched votes
run_train_dpo.slurm, run_train_sft.slurm, run_eval_dpo.slurm   fine-tuning and evaluation
run_beyond.slurm              MMLU, biographies, HotpotQA (split evidence)
run_probe*.slurm, run_guard_cpu.slurm                          probes and guard
run_maft_gen/train/eval.slurm Multiagent Finetuning and the learned judge
run_rep2.slurm                second run of the main comparison
submit_*.sh                   queue groups of jobs
run_analyses.sh               recomputes every table and statistic into analysis/ (no GPU)

llm_multiagent_debate/gsm/
  gen_gsm.py, eval_gsm.py     paper's code, minimally modified (see below)
  experiments.py              configurable debate runner (paper's exact prompts)
  conformity.py               controlled conformity experiment
  build_dpo_data.py, train_dpo.py, train_sft.py   DPO / SFT pipeline (TRL + PEFT)
  probe_conformity.py, probe_who_is_right.py, probe_guard.py      probes and guard
  build_maft_data.py, build_judge_data.py, judge_eval.py         Multiagent Finetuning, judge
  analyze_*.py, significance.py, token_cost.py                   analysis
  runs/<model>/               results (raw outputs not tracked; configs are)
llm_multiagent_debate/beyond/ MMLU, biography and HotpotQA experiments and evaluation
results/                      analysis outputs used in the report and poster
```

## Changes to the paper's code

`gen_gsm.py`:
1. Points the OpenAI client to the local vLLM server (`openai.api_base`, `openai.api_key`).
2. Model name `gpt-3.5-turbo-0301` → `debate-model` (the name vLLM serves).
3. Dataset path → the local GSM8K copy.
4. `temperature=1.0` set explicitly (the OpenAI default the paper relied on).
5. Removed a leftover debugger breakpoint (`pdb.set_trace()`) at the end.

`eval_gsm.py`: reads `gsm_3_2.json`, the file `gen_gsm.py` actually writes.

`experiments.py` and `conformity.py` import the paper's prompt functions and
initial prompt directly from `gen_gsm.py`, so all experiments use the paper's
wording. They differ from `gen_gsm.py` only in running questions in parallel,
capping answer length, and recording API errors instead of crashing.

## Running

Developed on the Télécom Paris GPU cluster (Slurm, RTX 3090, Python 3.11).
The scripts expect the project in `~/debate_project` (or set `WORK`).

```bash
git clone https://github.com/Marie-Jose-Tannoury/multiagent-debate-conformity.git ~/debate_project
cd ~/debate_project
bash setup_env.sh                       # once, on the login node
sbatch run_experiments.slurm            # default model: Qwen2.5-7B-Instruct
sbatch --export=ALL,MODEL=Qwen/Qwen2.5-3B-Instruct run_conformity.slurm
bash run_analyses.sh                    # all tables and statistics -> analysis/
```

Each `run_*.slurm` and `submit_*.sh` file starts with a comment giving its exact command.
All comparisons are paired on the same questions (exact McNemar test, 95 % bootstrap intervals).
