#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
BASE=/root/rivermind-data/models/Qwen2.5-0.5B-Instruct
INIT_ADAPTER=/root/rivermind-data/runs/student_05b_reverse_kl_kd_v1/final_adapter
PAIRS=/root/rivermind-data/runs/simpo_mining_reverse_kd_v1/simpo_pairs.jsonl
OUT=/root/rivermind-data/runs/student_05b_reverse_kl_simpo_v3
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== SIMPO V3 START (anti-displacement, natural pairs bo=1: lr=5e-6, e=1, sft_weight=1.0): $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"$PY" -m training.dpo_simpo.train_simpo \
  --model-path "$BASE" \
  --init-adapter-path "$INIT_ADAPTER" \
  --pairs-path "$PAIRS" \
  --output-dir "$OUT" \
  --beta 2.0 \
  --gamma 0.5 \
  --sft-weight 1.0 \
  --learning-rate 5e-6 \
  --epochs 1 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --boundary-oversample 1 \
  --logging-steps 5 \
  --seed 20261224

echo "=== SIMPO V3 DEV 500 EVAL START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"$PY" -m training.eval_student_zero_shot \
  --model-path "$BASE" \
  --adapter-path "$OUT/final_adapter" \
  --model-id student_05b_reverse_kl_simpo_v3 \
  --dev-data artifacts/datasets/edge_nlu_v1/dev.jsonl \
  --output-dir "$OUT/dev_eval" \
  --batch-size 32 \
  --max-new-tokens 128

echo "=== SIMPO V3 DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
