# Conformity in Multi-Agent LLM Debate

Deep Learning course project (CentraleSupélec, 2026–2027).

This project reproduces **Du et al., *Improving Factuality and Reasoning in
Language Models through Multiagent Debate* (ICML 2024)** with open models,
tests its main claims, and studies **conformity**: when and why debating
agents abandon correct answers to agree with their peers.

- Paper: https://arxiv.org/abs/2305.14325
- Original code (basis of `llm_multiagent_debate/`): https://github.com/composable-models/llm_multiagent_debate

## Overview

1. **Reproduction.** The paper's GSM8K debate, run with open models
   (Qwen2.5 1.5B/3B/7B-Instruct, Phi-3.5-mini-instruct) served locally with vLLM
   instead of `gpt-3.5-turbo`.
2. **Testing the paper's claims** on 500 GSM8K test questions:
   - debate vs single agent vs majority vote, including **voting at equal
     compute** (as many independent answers as the debate generates);
   - a **self-correction control** (one agent revising its own answer for the
     same number of rounds);
   - more agents (1–5) and more rounds (up to 4);
   - "stubborn" prompts that tell agents to keep their answer unless shown a mistake;
   - debates mixing two model families.
3. **Controlled conformity experiments.** A target agent answers alone, then
   sees *fabricated* peer solutions whose answer, number, tone and source we
   control (15 conditions, including a noise control with solutions to other
   questions, and pressure from a user instead of an agent). We also measure
   the agent's confidence beforehand, to test whether it gives in more when unsure.
4. **Fine-tuning against conformity** (in progress): DPO on preference pairs
   built from conformity runs on GSM8K *training* questions.

## Repository layout

```
setup_env.sh                 one-time setup (repos, environments, model download)
run_debate.slurm             paper's original script (gen_gsm.py + eval_gsm.py)
run_experiments.slurm        debate experiments (agents, rounds, voting, self-correction)
run_conformity.slurm         controlled conformity experiment (SPLIT=train for DPO data)
run_stubborn.slurm           debate + conformity with the stubborn prompt
run_mixed.slurm              mixed-model debate (Qwen2.5-3B + Phi-3.5-mini on one GPU)
submit_more.sh               queues the Phi, stubborn, mixed and training-data jobs

llm_multiagent_debate/gsm/
  gen_gsm.py, eval_gsm.py    paper's code, minimally modified (see below)
  experiments.py             configurable debate runner (paper's exact prompts)
  conformity.py              controlled conformity experiment
  analyze_debate.py          baselines, per-round accuracy, answer transitions
  analyze_conformity.py      conformity / correction rates, by condition and confidence
  runs/<model>/              results (raw outputs not tracked; summaries are)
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

```bash
bash setup_env.sh                       # once, on the login node
sbatch run_experiments.slurm            # default model: Qwen2.5-7B-Instruct
sbatch --export=ALL,MODEL=Qwen/Qwen2.5-3B-Instruct run_conformity.slurm
```

Analysis (no GPU needed), from `llm_multiagent_debate/gsm`:

```bash
python analyze_debate.py runs/Qwen2.5-7B-Instruct/debate_a3_r4.json
python analyze_conformity.py runs/Qwen2.5-7B-Instruct/conformity.jsonl
```
