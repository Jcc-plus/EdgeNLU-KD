#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
MOTHER=/root/rivermind-data/runs/mother_05b_best_merged
LLAMA_DIR=/root/rivermind-data/tools/llama.cpp
BIN="$LLAMA_DIR/build/bin"
GGUF_DIR=/root/rivermind-data/quant/gguf
QAT_DIR=/root/rivermind-data/quant/qat
OUT_ROOT=/root/rivermind-data/runs/step4_dev_quant
DEV_DATA=artifacts/datasets/edge_nlu_v1/dev.jsonl
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== STEP 2: GENTLE Q4_0-QAT & MATCHED-STEP FP16 CONTROL (100 steps, lr=1.5e-6) ==="

rm -rf "$QAT_DIR/run_qat_q4_0_gentle"
"$PY" -m quantization.qat_recovery.train_qat_q4_0 \
  --mode qat_q4_0 \
  --model-path "$MOTHER" \
  --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
  --output-dir "$QAT_DIR/run_qat_q4_0_gentle" \
  --max-steps 100 \
  --batch-size 8 \
  --gradient-accumulation-steps 2 \
  --learning-rate 1.5e-6 \
  --warmup-ratio 0.1 \
  --logging-steps 10 \
  --seed 20261224

"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$QAT_DIR/run_qat_q4_0_gentle/final_model" \
  --outtype f16 --outfile /tmp/qat_gentle_f16.gguf
"$BIN/llama-quantize" /tmp/qat_gentle_f16.gguf "$GGUF_DIR/05b_qat_q4_0_to_q4_0.gguf" Q4_0
rm -f /tmp/qat_gentle_f16.gguf

rm -rf "$QAT_DIR/run_matched_fp16_ctrl_gentle"
"$PY" -m quantization.qat_recovery.train_qat_q4_0 \
  --mode fp16_control \
  --model-path "$MOTHER" \
  --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
  --output-dir "$QAT_DIR/run_matched_fp16_ctrl_gentle" \
  --max-steps 100 \
  --batch-size 8 \
  --gradient-accumulation-steps 2 \
  --learning-rate 1.5e-6 \
  --warmup-ratio 0.1 \
  --logging-steps 10 \
  --seed 20261224

"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$QAT_DIR/run_matched_fp16_ctrl_gentle/final_model" \
  --outtype f16 --outfile "$GGUF_DIR/05b_matched_fp16_ctrl_f16.gguf"
"$BIN/llama-quantize" "$GGUF_DIR/05b_matched_fp16_ctrl_f16.gguf" \
  "$GGUF_DIR/05b_matched_fp16_ctrl_to_q4_0.gguf" Q4_0

sha256sum "$GGUF_DIR"/*.gguf /root/rivermind-data/quant/imatrix/imatrix.dat > "$GGUF_DIR/all_gguf_sha256.txt"

echo "=== STEP 2.3: ARCHIVE OLD lr=1e-5 REPORTS & RE-EVAL 3 GENTLE GGUFs ON DEV 500 ==="
for name in dev_05b_matched_fp16_ctrl_f16 dev_05b_matched_fp16_ctrl_q4_0 dev_05b_q4_0_qat_to_q4_0; do
  if [[ -d "$OUT_ROOT/$name" && ! -d "$OUT_ROOT/${name}_lr1e5_s200" ]]; then
    mv "$OUT_ROOT/$name" "$OUT_ROOT/${name}_lr1e5_s200"
  fi
done

run_eval() {
  local id="$1"
  local gguf="$2"
  local gbnf="${3:-}"
  echo "--- DEV EVAL: $id ---"
  if [[ -n "$gbnf" ]]; then
    "$PY" -m quantization.eval_gguf \
      --gguf-path "$gguf" \
      --tokenizer-path "$MOTHER" \
      --model-id "$id" \
      --data "$DEV_DATA" \
      --expected-split dev \
      --prompt-mode zero_shot \
      --gbnf-path "$gbnf" \
      --output-dir "$OUT_ROOT/$id" \
      --ngl 99 --ctx-size 4096 --max-new-tokens 128 --allow-overwrite
  else
    "$PY" -m quantization.eval_gguf \
      --gguf-path "$gguf" \
      --tokenizer-path "$MOTHER" \
      --model-id "$id" \
      --data "$DEV_DATA" \
      --expected-split dev \
      --prompt-mode zero_shot \
      --output-dir "$OUT_ROOT/$id" \
      --ngl 99 --ctx-size 4096 --max-new-tokens 128 --allow-overwrite
  fi
}

run_eval "dev_05b_matched_fp16_ctrl_f16"  "$GGUF_DIR/05b_matched_fp16_ctrl_f16.gguf"
run_eval "dev_05b_matched_fp16_ctrl_q4_0" "$GGUF_DIR/05b_matched_fp16_ctrl_to_q4_0.gguf"
run_eval "dev_05b_q4_0_qat_to_q4_0"       "$GGUF_DIR/05b_qat_q4_0_to_q4_0.gguf"

echo "=== STEP 3: SELECT BEST Q4 & RUN GBNF DEV ADMISSION ==="
BEST_Q4_INFO="$("$PY" -c "
import json
order = [
    ('q4_k_m', 'dev_05b_q4_k_m', '$GGUF_DIR/05b_best_q4_k_m.gguf'),
    ('q4_k_m_imatrix', 'dev_05b_q4_k_m_imatrix', '$GGUF_DIR/05b_best_q4_k_m_imatrix.gguf'),
    ('q4_0_rtn', 'dev_05b_q4_0_rtn', '$GGUF_DIR/05b_best_q4_0.gguf'),
    ('q4_0_qat', 'dev_05b_q4_0_qat_to_q4_0', '$GGUF_DIR/05b_qat_q4_0_to_q4_0.gguf'),
]
scored = []
for idx, (tag, rid, path) in enumerate(order):
    s = json.load(open(f'$OUT_ROOT/{rid}/eval_summary.json'))
    scored.append((-s['overall_em_percent'], -(s['id_slot_micro_f1'] or 0.0), idx, tag, path))
scored.sort()
print(scored[0][3] + '|' + scored[0][4])
")"
BEST_Q4_TAG="${BEST_Q4_INFO%%|*}"
BEST_Q4_PATH="${BEST_Q4_INFO##*|}"
echo "BEST_Q4_WINNER: $BEST_Q4_TAG ($BEST_Q4_PATH)"
echo "$BEST_Q4_TAG" > "$OUT_ROOT/best_q4_winner.txt"

run_eval "dev_05b_q4_k_m_gbnf" "$GGUF_DIR/05b_best_q4_k_m.gguf" "quantization/nlu_schema.gbnf"
if [[ "$BEST_Q4_TAG" != "q4_k_m" ]]; then
  run_eval "dev_05b_best_q4_gbnf" "$BEST_Q4_PATH" "quantization/nlu_schema.gbnf"
fi

echo "=== FINAL DEV 500 QUANT + GBNF SUMMARY ==="
"$PY" -c "
import glob, json
for p in sorted(glob.glob('$OUT_ROOT/*/eval_summary.json')):
    s = json.load(open(p))
    print(f\"{s['model_id']:40s} size={s['gguf_mb']:6.1f}MB EM={s['overall_em_percent']:5.2f}% ID={s['id_em_percent']:5.2f}% IDF1={100*(s['id_slot_micro_f1'] or 0):5.2f}% RejF1={100*s['reject_f1']:5.2f}% ClaF1={100*s['clarify_f1']:5.2f}% PF={s['json_parse_fail_count']} GBNF={s['gbnf_enabled']}\")
"
echo "=== GENTLE QAT + GBNF DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
