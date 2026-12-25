#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <winning_adapter_dir>" >&2
  exit 2
fi
WINNING_ADAPTER="$1"

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
BASE=/root/rivermind-data/models/Qwen2.5-0.5B-Instruct
MOTHER=/root/rivermind-data/runs/mother_05b_best_merged
LLAMA_DIR=/root/rivermind-data/tools/llama.cpp
BIN="$LLAMA_DIR/build/bin"
GGUF_DIR=/root/rivermind-data/quant/gguf
QAT_DIR=/root/rivermind-data/quant/qat
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== STEP B.4: MERGE MOTHER MODEL ($WINNING_ADAPTER) ==="
rm -rf "$MOTHER"
"$PY" -m training.merge_lora \
  --model-path "$BASE" \
  --adapter-path "$WINNING_ADAPTER" \
  --output-dir "$MOTHER" \
  --dev-data artifacts/datasets/edge_nlu_v1/dev.jsonl \
  --parity-samples 16

echo "=== STEP C.1: EXPORT PTQ + IMATRIX GGUFs ==="
bash quantization/export_gguf.sh

echo "=== STEP C.2: VERIFY Q4_0 EXPORTER GRID ALIGNMENT ==="
"$PY" -m pytest -q tests/test_qat_q4_0.py
"$PY" -m quantization.qat_recovery.fake_quant_q4_0 \
  --f16-gguf "$GGUF_DIR/05b_best_f16.gguf" \
  --q4-0-gguf "$GGUF_DIR/05b_best_q4_0.gguf" \
  --output-json "$QAT_DIR/qat_grid_alignment_report.json"

echo "=== STEP C.3a: Q4_0 BLOCK-32 STE QAT RECOVERY (200 steps, lr=1e-5) ==="
rm -rf "$QAT_DIR/run_qat_q4_0"
"$PY" -m quantization.qat_recovery.train_qat_q4_0 \
  --mode qat_q4_0 \
  --model-path "$MOTHER" \
  --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
  --output-dir "$QAT_DIR/run_qat_q4_0" \
  --max-steps 200 \
  --batch-size 8 \
  --gradient-accumulation-steps 2 \
  --learning-rate 1e-5 \
  --seed 20261224

"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$QAT_DIR/run_qat_q4_0/final_model" \
  --outtype f16 --outfile /tmp/qat_q4_0_f16.gguf
"$BIN/llama-quantize" /tmp/qat_q4_0_f16.gguf "$GGUF_DIR/05b_qat_q4_0_to_q4_0.gguf" Q4_0
rm -f /tmp/qat_q4_0_f16.gguf

echo "=== STEP C.3b: MATCHED-STEP FP16 CONTROL (200 steps, lr=1e-5) ==="
rm -rf "$QAT_DIR/run_matched_fp16_ctrl"
"$PY" -m quantization.qat_recovery.train_qat_q4_0 \
  --mode fp16_control \
  --model-path "$MOTHER" \
  --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
  --output-dir "$QAT_DIR/run_matched_fp16_ctrl" \
  --max-steps 200 \
  --batch-size 8 \
  --gradient-accumulation-steps 2 \
  --learning-rate 1e-5 \
  --seed 20261224

"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$QAT_DIR/run_matched_fp16_ctrl/final_model" \
  --outtype f16 --outfile "$GGUF_DIR/05b_matched_fp16_ctrl_f16.gguf"
"$BIN/llama-quantize" "$GGUF_DIR/05b_matched_fp16_ctrl_f16.gguf" \
  "$GGUF_DIR/05b_matched_fp16_ctrl_to_q4_0.gguf" Q4_0

echo "--- ALL GGUFs ---"
ls -lh "$GGUF_DIR"
sha256sum "$GGUF_DIR"/*.gguf /root/rivermind-data/quant/imatrix/imatrix.dat > "$GGUF_DIR/all_gguf_sha256.txt"
cat "$GGUF_DIR/all_gguf_sha256.txt"
echo "=== MERGE + EXPORT + QAT DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
