#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
LLAMA_DIR=/root/rivermind-data/tools/llama.cpp
BIN="$LLAMA_DIR/build/bin"
MOTHER=/root/rivermind-data/runs/mother_05b_best_merged
BASE15B=/root/rivermind-data/models/Qwen2.5-1.5B-Instruct
GGUF_DIR=/root/rivermind-data/quant/gguf
IMAT_DIR=/root/rivermind-data/quant/imatrix
export PYTHONUNBUFFERED=1

mkdir -p "$GGUF_DIR" "$IMAT_DIR"

echo "=== EXPORT GGUF PTQ + IMATRIX START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

echo "--- 1. Prepare imatrix corpus from Train-derived calibration.jsonl ---"
"$PY" -m quantization.prepare_imatrix_corpus \
  --model-path "$MOTHER" \
  --calibration-data artifacts/datasets/edge_nlu_v1/calibration.jsonl \
  --output-txt "$IMAT_DIR/calibration_corpus.txt"

echo "--- 2. Convert 0.5B best merged -> FP16 GGUF ---"
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MOTHER" \
  --outtype f16 \
  --outfile "$GGUF_DIR/05b_best_f16.gguf"

echo "--- 3. Quantize 0.5B PTQ: Q8_0, Q4_0, Q4_K_M ---"
"$BIN/llama-quantize" "$GGUF_DIR/05b_best_f16.gguf" "$GGUF_DIR/05b_best_q8_0.gguf" Q8_0
"$BIN/llama-quantize" "$GGUF_DIR/05b_best_f16.gguf" "$GGUF_DIR/05b_best_q4_0.gguf" Q4_0
"$BIN/llama-quantize" "$GGUF_DIR/05b_best_f16.gguf" "$GGUF_DIR/05b_best_q4_k_m.gguf" Q4_K_M

echo "--- 4. Compute imatrix on 0.5B FP16 ---"
"$BIN/llama-imatrix" \
  -m "$GGUF_DIR/05b_best_f16.gguf" \
  -f "$IMAT_DIR/calibration_corpus.txt" \
  -o "$IMAT_DIR/imatrix.dat" \
  -ngl 99 -c 512 --chunks 200

echo "--- 5. Quantize 0.5B Q4_K_M + imatrix ---"
"$BIN/llama-quantize" \
  --imatrix "$IMAT_DIR/imatrix.dat" \
  "$GGUF_DIR/05b_best_f16.gguf" \
  "$GGUF_DIR/05b_best_q4_k_m_imatrix.gguf" \
  Q4_K_M

echo "--- 6. Convert untrained 1.5B -> /tmp F16 -> Q4_K_M (delete /tmp F16) ---"
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$BASE15B" \
  --outtype f16 \
  --outfile /tmp/15b_base_f16.gguf
"$BIN/llama-quantize" /tmp/15b_base_f16.gguf "$GGUF_DIR/15b_base_q4_k_m.gguf" Q4_K_M
rm -f /tmp/15b_base_f16.gguf

echo "--- 7. Record sizes & SHA-256 ---"
ls -lh "$GGUF_DIR"
sha256sum "$GGUF_DIR"/*.gguf "$IMAT_DIR/imatrix.dat" > "$GGUF_DIR/export_sha256.txt"
cat "$GGUF_DIR/export_sha256.txt"
echo "=== EXPORT GGUF PTQ + IMATRIX DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
