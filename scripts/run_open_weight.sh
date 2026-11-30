#!/usr/bin/env bash
# Every experiment of one open-weight MLLM: serve it with vLLM as its config states, run the
# drift, re-injection, random-text and decomposition drivers (for EXAONE-4.5 also the decomposition
# at temperature 0.3), stop vLLM, and run the attention captures, which load the model with
# Hugging Face Transformers.
#
# Usage (from the repository root, on four GPUs):
#   bash scripts/run_open_weight.sh llama4_scout | qwen3_5_122b_a10b | exaone4_5_33b
# Environment: PYTHON (default python), CUDA_VISIBLE_DEVICES (default 0,1,2,3), and HF_TOKEN for
# the gated Llama-4-Scout checkpoint. GPT-5.1 and Gemini-3-Flash run only the decomposition:
#   python -m experiments.decomposition gpt5_1
set -euo pipefail
MODEL=${1:?usage: bash scripts/run_open_weight.sh <llama4_scout|qwen3_5_122b_a10b|exaone4_5_33b>}
PY=${PYTHON:-python}
PORT=8000
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
LOG=outputs/logs/vllm_${MODEL}.log

case "$MODEL" in
  llama4_scout)
    SERVE=("$PY" -m vllm.entrypoints.cli.main serve meta-llama/Llama-4-Scout-17B-16E-Instruct
           --quantization fp8 --max-model-len 16384 --gpu-memory-utilization 0.85) ;;
  qwen3_5_122b_a10b)
    SERVE=("$PY" -m vllm.entrypoints.cli.main serve Qwen/Qwen3.5-122B-A10B-FP8
           --max-model-len 16384 --gpu-memory-utilization 0.85 --max-num-seqs 128) ;;
  exaone4_5_33b)
    SERVE=("$PY" scripts/serve_exaone.py serve LGAI-EXAONE/EXAONE-4.5-33B-FP8
           --max-model-len 32768 --gpu-memory-utilization 0.80) ;;
  *) echo "unknown open-weight model: $MODEL" >&2; exit 1 ;;
esac

"${SERVE[@]}" --tensor-parallel-size 4 --port $PORT --host 127.0.0.1 --dtype auto \
  --trust-remote-code >> "$LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for _ in $(seq 180); do
  curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && break
  sleep 10
done
curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null || { echo "vLLM did not start; see $LOG" >&2; exit 1; }

"$PY" -m experiments.drift "$MODEL"
"$PY" -m experiments.reinjection "$MODEL"
"$PY" -m experiments.reinjection "$MODEL" --random-text
"$PY" -m experiments.decomposition "$MODEL"
if [ "$MODEL" = exaone4_5_33b ]; then
  "$PY" -m experiments.decomposition "$MODEL" --temperature 0.3
fi

kill $VLLM_PID; wait $VLLM_PID 2>/dev/null || true
trap - EXIT
if [ "$MODEL" = qwen3_5_122b_a10b ]; then
  export ATTN_GPU0_GIB=70 ATTN_OTHER_GIB=65  # the 244 GB BF16 base needs most of four 80 GB GPUs
fi
"$PY" -m experiments.attention "$MODEL"
