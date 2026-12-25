#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
MOTHER=/root/rivermind-data/runs/mother_05b_best_merged
BASE15B=/root/rivermind-data/models/Qwen2.5-1.5B-Instruct
GGUF_DIR=/root/rivermind-data/quant/gguf
OUT_ROOT=/root/rivermind-data/runs/step4_dev_quant
DEV_DATA=artifacts/datasets/edge_nlu_v1/dev.jsonl
export PYTHONUNBUFFERED=1

mkdir -p "$OUT_ROOT"

run_eval() {
  local id="$1"
  local gguf="$2"
  local tok="$3"
  local mode="$4"
  echo "=== DEV QUANT EVAL: $id ($gguf) ==="
  "$PY" -m quantization.eval_gguf \
    --gguf-path "$gguf" \
    --tokenizer-path "$tok" \
    --model-id "$id" \
    --data "$DEV_DATA" \
    --expected-split dev \
    --prompt-mode "$mode" \
    --output-dir "$OUT_ROOT/$id" \
    --ngl 99 \
    --ctx-size 4096 \
    --max-new-tokens 128 \
    --allow-overwrite
}

echo "=== STEP D: DEV 500 QUANTIZATION SWEEP START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
run_eval "dev_05b_best_f16"                "$GGUF_DIR/05b_best_f16.gguf"                 "$MOTHER"  "zero_shot"
run_eval "dev_05b_matched_fp16_ctrl_f16"   "$GGUF_DIR/05b_matched_fp16_ctrl_f16.gguf"    "$MOTHER"  "zero_shot"
run_eval "dev_05b_matched_fp16_ctrl_q4_0"  "$GGUF_DIR/05b_matched_fp16_ctrl_to_q4_0.gguf" "$MOTHER" "zero_shot"
run_eval "dev_05b_q8_0"                    "$GGUF_DIR/05b_best_q8_0.gguf"                "$MOTHER"  "zero_shot"
run_eval "dev_05b_q4_0_rtn"                "$GGUF_DIR/05b_best_q4_0.gguf"                "$MOTHER"  "zero_shot"
run_eval "dev_05b_q4_0_qat_to_q4_0"        "$GGUF_DIR/05b_qat_q4_0_to_q4_0.gguf"         "$MOTHER"  "zero_shot"
run_eval "dev_05b_q4_k_m"                  "$GGUF_DIR/05b_best_q4_k_m.gguf"              "$MOTHER"  "zero_shot"
run_eval "dev_05b_q4_k_m_imatrix"          "$GGUF_DIR/05b_best_q4_k_m_imatrix.gguf"      "$MOTHER"  "zero_shot"
run_eval "dev_15b_base_q4_k_m"             "$GGUF_DIR/15b_base_q4_k_m.gguf"              "$BASE15B" "few_shot5"

echo "=== STEP D SUMMARY ==="
"$PY" -c "
import glob, json, os
rows = []
for p in sorted(glob.glob('$OUT_ROOT/*/eval_summary.json')):
    s = json.load(open(p))
    rows.append((s['model_id'], s['gguf_mb'], s['overall_em_percent'], s['id_em_percent'], 100*(s['id_slot_micro_f1'] or 0), 100*s['reject_f1'], 100*s['clarify_f1'], s['json_parse_fail_count']))
for r in rows:
    print(f'{r[0]:32s} size={r[1]:6.1f}MB EM={r[2]:5.2f}% ID={r[3]:5.2f}% IDF1={r[4]:5.2f}% RejF1={r[5]:5.2f}% ClaF1={r[6]:5.2f}% ParseFail={r[7]}')
"
echo "=== STEP D: DEV 500 QUANTIZATION SWEEP DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
