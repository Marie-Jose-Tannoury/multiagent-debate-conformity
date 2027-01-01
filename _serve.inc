# --- start vLLM ($MODEL, extra flags in $SERVE_ARGS) and wait until it answers ---
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 20000))}
export OPENAI_API_BASE="http://localhost:$PORT/v1"
source "$WORK/venv_vllm/bin/activate"
vllm serve "$MODEL" --port "$PORT" --max-model-len 16384 --gpu-memory-utilization 0.90 $SERVE_ARGS \
    > "$WORK/logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
deactivate
for i in $(seq 1 90); do
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "vLLM server crashed:"; tail -n 40 "$WORK/logs/vllm_${SLURM_JOB_ID}.log"; exit 1
    fi
    curl -sf "localhost:$PORT/v1/models" > /dev/null && break
    sleep 10
done
curl -sf "localhost:$PORT/v1/models" > /dev/null || { echo "server not ready"; kill $SERVER_PID; exit 1; }
echo "Server ready on port $PORT"
