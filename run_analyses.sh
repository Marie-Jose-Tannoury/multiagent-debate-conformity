#!/bin/bash
# Runs every analysis on every finished result and saves the outputs in
# ~/debate_project/analysis/. Safe to re-run any time (no GPU needed):
#   bash run_analyses.sh
cd "$HOME/debate_project/llm_multiagent_debate/gsm"
module load python/3.11.13 2>/dev/null
source "$HOME/debate_project/venv_debate/bin/activate"
OUT="$HOME/debate_project/analysis"
mkdir -p "$OUT"
rm -f "$OUT"/*.txt

# Skip files still being written by a running job (modified < 2 min ago).
finished() { [ -s "$1" ] && [ -z "$(find "$1" -mmin -2)" ]; }

# 1. Debate experiments, one file per model / dataset folder
for dir in runs/*/; do
    name=$(basename "$dir")
    files=$(ls "$dir"debate_*.json "$dir"sample_*.json "$dir"q*.json "$dir"p*.json "$dir"s*w.json 2>/dev/null \
            | grep -v _config | sort -u)
    [ -z "$files" ] && continue
    for f in $files; do
        finished "$f" || { echo "(still running: $f)" >> "$OUT/debate_$name.txt"; continue; }
        echo "################ $f" >> "$OUT/debate_$name.txt"
        python analyze_debate.py "$f" >> "$OUT/debate_$name.txt" 2>&1
        echo >> "$OUT/debate_$name.txt"
    done
done

# 2. Aggregation methods on the main debate of every model / dataset
mains=$(for f in runs/*/debate_a3_r4.json; do finished "$f" && echo "$f"; done)
[ -n "$mains" ] && python analyze_aggregation.py $mains > "$OUT/aggregation.txt" 2>&1 \
    && mv aggregation_summary.csv "$OUT/" 2>/dev/null

# 2b. When does debate help? (questions grouped by round-1 agreement)
[ -n "$mains" ] && [ -f analyze_agreement.py ] && python analyze_agreement.py $mains > "$OUT/agreement.txt" 2>&1

# 3. Conformity experiments (test questions only)
for f in runs/*/conformity*.jsonl; do
    case "$f" in *_train.jsonl) continue ;; esac
    finished "$f" || continue
    name=$(basename "$(dirname "$f")")_$(basename "$f" .jsonl)
    python analyze_conformity.py "$f" > "$OUT/$name.txt" 2>&1
done

# 4. Fine-tuning: training data built and training logs
for d in runs/*/dpo runs/*/dpo_*; do
    [ -d "$d" ] && ls -l "$d" > "$OUT/dpo_data_$(basename "$(dirname "$d")")_$(basename "$d").txt"
done
for log in "$HOME"/debate_project/logs/train-dpo_*.out; do
    [ -f "$log" ] && tail -n 60 "$log" > "$OUT/$(basename "$log" .out).txt"
done

# 5. Beyond math: MMLU and biographies
B="$HOME/debate_project/llm_multiagent_debate/beyond"
if [ -d "$B/runs" ]; then
    cd "$B"
    for d in runs/*-mmlu; do
        [ -d "$d" ] || continue
        files=$(for f in "$d"/*.json; do case "$f" in *_config.json) ;; *) finished "$f" && echo "$f" ;; esac; done)
        [ -n "$files" ] && python evaluate_beyond.py mmlu $files > "$OUT/beyond_$(basename "$d").txt" 2>&1
    done
    for d in runs/*-hotpot; do
        [ -d "$d" ] || continue
        files=$(for f in "$d"/*.json; do case "$f" in *_config.json) ;; *) finished "$f" && echo "$f" ;; esac; done)
        [ -n "$files" ] && python evaluate_beyond.py hotpot $files > "$OUT/beyond_$(basename "$d").txt" 2>&1
    done
    for d in runs/*-hotpotcmp; do
        [ -d "$d" ] || continue
        files=$(for f in "$d"/*.json; do case "$f" in *_config.json) ;; *) finished "$f" && echo "$f" ;; esac; done)
        [ -n "$files" ] && python evaluate_beyond.py hotpot $files > "$OUT/beyond_$(basename "$d").txt" 2>&1
        if finished "$d/debate_split_a3_r4.json" && finished "$d/sample_split_12.json"; then
            python hotpot_paired.py "$d/debate_split_a3_r4.json" "$d/sample_split_12.json" >> "$OUT/beyond_$(basename "$d").txt" 2>&1
        fi
    done
    for d in runs/*-bio; do
        [ -d "$d" ] && python evaluate_beyond.py bio "$d"/*.json > "$OUT/beyond_$(basename "$d").txt" 2>&1
    done
fi

# 6. Paired significance tests (GSM8K) and real cost in tokens
cd "$HOME/debate_project/llm_multiagent_debate/gsm"
python significance.py > "$OUT/significance.txt" 2>&1
deactivate
source "$HOME/debate_project/venv_vllm/bin/activate"
python token_cost.py > "$OUT/token_cost.txt" 2>&1
deactivate

# 7. Probes and training curves
cp "$HOME/debate_project/llm_multiagent_debate/gsm/probes/"*.txt "$HOME/debate_project/llm_multiagent_debate/gsm/probes/"*.json "$OUT/" 2>/dev/null
cd "$HOME/debate_project"
[ -f training_curves.py ] && python3 training_curves.py > /dev/null 2>&1

# 8. Bundle everything to send
cd "$HOME/debate_project"
for f in "$HOME/debate_project/llm_multiagent_debate/gsm/runs/"*/judge_results.txt; do
    [ -f "$f" ] && cp "$f" "$OUT/judge_$(basename "$(dirname "$f")").txt"
done
tar czf analysis.tar.gz analysis
echo "Analyses saved in $OUT:"
ls -1 "$OUT"
echo
echo "Bundled into ~/debate_project/analysis.tar.gz"
