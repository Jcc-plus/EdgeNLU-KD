#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
LOG_DIR=/root/rivermind-data/EdgeNLU-KD/artifacts/logs/2026-12-25
mkdir -p "$LOG_DIR"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== CLOUD TESTS FOR MINIRBT EVAL & SIMPO START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"$PY" -m pytest -q tests/test_minirbt_eval.py tests/test_simpo.py

echo "=== PHASE 2: MINIRBT E30 + DUAL ONNX START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
bash scripts/run_minirbt_e30.sh

echo "=== PHASE 3.2: SIMPO MINING START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"$PY" -m training.dpo_simpo.mine_simpo_pairs \
  --model-path /root/rivermind-data/models/Qwen2.5-0.5B-Instruct \
  --adapter-path /root/rivermind-data/runs/student_05b_reverse_kl_kd_v1/final_adapter \
  --model-id student_05b_reverse_kl_kd_v1 \
  --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
  --output-dir /root/rivermind-data/runs/simpo_mining_reverse_kd_v1 \
  --batch-size 64 \
  --max-new-tokens 128

echo "=== PHASE 2 & SIMPO MINING DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
