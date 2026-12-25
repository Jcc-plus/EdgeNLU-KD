#!/usr/bin/env bash
# Turnkey Step 2 execution script (run on AutoDL RTX 4090 inside /root/rivermind-data/EdgeNLU-KD).
# Usage:
#   bash scripts/run_step2_training.sh minirbt
#   bash scripts/run_step2_training.sh teacher
#   bash scripts/run_step2_training.sh admit
#   bash scripts/run_step2_training.sh extract
set -euo pipefail

PY="${PY:-/root/rivermind-data/venvs/edge_nlu/bin/python}"
REPO="${REPO:-/root/rivermind-data/EdgeNLU-KD}"
MODELS="${MODELS:-/root/rivermind-data/models}"
RUNS="${RUNS:-/root/rivermind-data/runs}"
TRAIN_DATA="${REPO}/artifacts/datasets/edge_nlu_v1/train.jsonl"
DEV_DATA="${REPO}/artifacts/datasets/edge_nlu_v1/dev.jsonl"

TEACHER_MODEL="${MODELS}/Qwen2.5-7B-Instruct"
MINIRBT_MODEL="${MODELS}/minirbt-h256"
BASELINE_05_REPORT="${RUNS}/dev_qwen25_05b_fewshot5_v1/eval_report.json"
BASELINE_05_PER_SAMPLE="${RUNS}/dev_qwen25_05b_fewshot5_v1/per_sample.jsonl"

MINIRBT_OUT="${MINIRBT_OUT:-${RUNS}/dev_minirbt_h256_v2}"
TEACHER_OUT="${TEACHER_OUT:-${RUNS}/teacher_lora_e1_v2}"
TEACHER_ADMIT_OUT="${TEACHER_ADMIT_OUT:-${RUNS}/teacher_lora_e1_v2_dev_admission}"
LOGITS_OUT="${LOGITS_OUT:-/root/rivermind-data/kd_cache/teacher_e1_top64_t2_v1}"

# Adjust batch size based on longest-sample VRAM smoke test results in docs/14_step2_ready_for_training.md.
TEACHER_BS="${TEACHER_BS:-1}"
TEACHER_GA="${TEACHER_GA:-16}"
TEACHER_EPOCHS="${TEACHER_EPOCHS:-1}"
TEACHER_MAX_LEN="${TEACHER_MAX_LEN:-1024}"

cd "${REPO}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cmd="${1:-}"
case "${cmd}" in
  minirbt)
    mkdir -p "${MINIRBT_OUT}"
    "${PY}" -X utf8 -m training.train_minirbt \
      --model-path "${MINIRBT_MODEL}" \
      --train-data "${TRAIN_DATA}" \
      --dev-data "${DEV_DATA}" \
      --output-dir "${MINIRBT_OUT}" \
      --device cuda \
      --batch-size 32 \
      --epochs 5 \
      --learning-rate 5e-4 \
      2>&1 | tee "${MINIRBT_OUT}/training_console.log"
    "${PY}" -X utf8 -m eval.eval_nlu \
      --gold "${DEV_DATA}" \
      --predictions "${MINIRBT_OUT}/dev_predictions.jsonl" \
      --support-ids "${MINIRBT_OUT}/dev_support_ids.txt" \
      --missing-policy fail \
      --output "${MINIRBT_OUT}/eval_report.json" \
      --per-sample-output "${MINIRBT_OUT}/per_sample.jsonl"
    "${PY}" -X utf8 -m training.export_minirbt_onnx \
      --model-path "${MINIRBT_MODEL}" \
      --checkpoint "${MINIRBT_OUT}/best_model.pt" \
      --dev-data "${DEV_DATA}" \
      --output-dir "${MINIRBT_OUT}/onnx" \
      --opset 14
    ;;
  teacher)
    mkdir -p "${TEACHER_OUT}"
    nohup "${PY}" -X utf8 -m training.train_teacher_lora \
      --model-path "${TEACHER_MODEL}" \
      --train-data "${TRAIN_DATA}" \
      --output-dir "${TEACHER_OUT}" \
      --batch-size "${TEACHER_BS}" \
      --gradient-accumulation-steps "${TEACHER_GA}" \
      --epochs "${TEACHER_EPOCHS}" \
      --max-length "${TEACHER_MAX_LEN}" \
      --learning-rate 1e-4 \
      --warmup-ratio 0.03 \
      --logging-steps 10 \
      --save-steps 100 \
      > "${TEACHER_OUT}/training_console.log" 2>&1 < /dev/null &
    echo $! > "${TEACHER_OUT}/training.pid"
    echo "Started teacher LoRA PID=$(cat "${TEACHER_OUT}/training.pid") log=${TEACHER_OUT}/training_console.log"
    ;;
  admit)
    mkdir -p "${TEACHER_ADMIT_OUT}"
    "${PY}" -X utf8 -m training.eval_teacher_admission \
      --model-path "${TEACHER_MODEL}" \
      --adapter-path "${TEACHER_OUT}/final_adapter" \
      --dev-data "${DEV_DATA}" \
      --baseline-report "${BASELINE_05_REPORT}" \
      --baseline-per-sample "${BASELINE_05_PER_SAMPLE}" \
      --output-dir "${TEACHER_ADMIT_OUT}" \
      --batch-size 8 \
      --max-new-tokens 128 \
      --resume \
      2>&1 | tee "${TEACHER_ADMIT_OUT}/eval_console.log"
    ;;
  extract)
    mkdir -p "${LOGITS_OUT}"
    "${PY}" -X utf8 -m training.extract_logits \
      --model-path "${TEACHER_MODEL}" \
      --adapter-path "${TEACHER_OUT}/final_adapter" \
      --train-data "${TRAIN_DATA}" \
      --admission-report "${TEACHER_ADMIT_OUT}/admission_report.json" \
      --output-dir "${LOGITS_OUT}" \
      --top-k 64 \
      --temp 2.0 \
      --valid-vocab-size 151936 \
      --max-length "${TEACHER_MAX_LEN}" \
      --batch-size 4 \
      --shard-size 500 \
      --resume \
      2>&1 | tee "${LOGITS_OUT}/extract_console.log"
    ;;
  *)
    echo "Usage: bash scripts/run_step2_training.sh {minirbt|teacher|admit|extract}" >&2
    exit 2
    ;;
esac
