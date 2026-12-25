#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
MODEL=/root/rivermind-data/models/minirbt-h256
OUT=/root/rivermind-data/runs/dev_minirbt_h256_e30
export PYTHONUNBUFFERED=1

echo "=== MINIRBT E30 START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"$PY" -m training.train_minirbt \
  --model-path "$MODEL" \
  --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
  --dev-data artifacts/datasets/edge_nlu_v1/dev.jsonl \
  --output-dir "$OUT" \
  --device cuda \
  --batch-size 32 \
  --epochs 30 \
  --learning-rate 5e-4 \
  --seed 20261224

"$PY" -m eval.eval_nlu \
  --gold artifacts/datasets/edge_nlu_v1/dev.jsonl \
  --predictions "$OUT/dev_predictions.jsonl" \
  --support-ids "$OUT/dev_support_ids.txt" \
  --fail-on-missing \
  --output "$OUT/dev_eval_report.json" \
  --per-sample-output "$OUT/dev_per_sample.jsonl"

echo "--- Export dynamic ONNX ---"
"$PY" -m training.export_minirbt_onnx \
  --model-path "$MODEL" \
  --checkpoint "$OUT/best_model.pt" \
  --dev-data artifacts/datasets/edge_nlu_v1/dev.jsonl \
  --output-dir "$OUT/onnx_dynamic" \
  --onnx-name minirbt_h256.onnx \
  --opset 14 \
  --verify-samples 32 \
  --max-abs-tol 1e-3

echo "--- Export static-192 ONNX ---"
"$PY" -m training.export_minirbt_onnx \
  --model-path "$MODEL" \
  --checkpoint "$OUT/best_model.pt" \
  --dev-data artifacts/datasets/edge_nlu_v1/dev.jsonl \
  --output-dir "$OUT/onnx_static192" \
  --onnx-name minirbt_h256_static192.onnx \
  --opset 14 \
  --static-seq-len 192 \
  --verify-samples 32 \
  --max-abs-tol 1e-3

echo "=== MINIRBT E30 DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
