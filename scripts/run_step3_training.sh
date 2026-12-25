#!/usr/bin/env bash
# Step 3 formal candidate training + Dev evaluation on RTX 4090.
# Usage:
#   bash scripts/run_step3_training.sh {lora_sft|full_sft|forward_kd|reverse_kd|skew_kd}
#   bash scripts/run_step3_training.sh eval <run_dir> <lora|full>
set -euo pipefail

PY="${PY:-/root/rivermind-data/venvs/edge_nlu/bin/python}"
REPO="${REPO:-/root/rivermind-data/EdgeNLU-KD}"
MODELS="${MODELS:-/root/rivermind-data/models}"
RUNS="${RUNS:-/root/rivermind-data/runs}"
STUDENT_MODEL="${STUDENT_MODEL:-${MODELS}/Qwen2.5-0.5B-Instruct}"
DEV_DATA="${REPO}/artifacts/datasets/edge_nlu_v1/dev.jsonl"
TRAIN_DATA="${REPO}/artifacts/datasets/edge_nlu_v1/train.jsonl"
LOGITS_DIR="${LOGITS_DIR:-/root/rivermind-data/kd_cache/teacher_e1_top64_t2_v1}"

STUDENT_BS="${STUDENT_BS:-8}"
STUDENT_GA="${STUDENT_GA:-2}"
STUDENT_EPOCHS="${STUDENT_EPOCHS:-1}"
STUDENT_MAX_LEN="${STUDENT_MAX_LEN:-1024}"
LORA_LR="${LORA_LR:-1e-4}"
FULL_LR="${FULL_LR:-2e-5}"
KD_TEMP="${KD_TEMP:-2.0}"
KD_ALPHA="${KD_ALPHA:-0.5}"
SKEW_LAM="${SKEW_LAM:-0.1}"
SAVE_STEPS="${SAVE_STEPS:-0}"
EVAL_BS="${EVAL_BS:-32}"

cd "${REPO}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_eval() {
  local out_dir="$1"
  local finetune_type="$2"
  local model_id="$3"
  mkdir -p "${out_dir}/dev_eval"
  if [[ "${finetune_type}" == "lora" ]]; then
    "${PY}" -X utf8 -m training.eval_student_zero_shot \
      --model-path "${STUDENT_MODEL}" \
      --adapter-path "${out_dir}/final_adapter" \
      --model-id "${model_id}" \
      --dev-data "${DEV_DATA}" \
      --output-dir "${out_dir}/dev_eval" \
      --batch-size "${EVAL_BS}" \
      --max-new-tokens 128
  else
    "${PY}" -X utf8 -m training.eval_student_zero_shot \
      --model-path "${out_dir}/final_model" \
      --model-id "${model_id}" \
      --dev-data "${DEV_DATA}" \
      --output-dir "${out_dir}/dev_eval" \
      --batch-size "${EVAL_BS}" \
      --max-new-tokens 128
  fi
}

cmd="${1:-}"
case "${cmd}" in
  lora_sft)
    OUT="${OUT:-${RUNS}/student_05b_lora_sft_v1}"
    mkdir -p "${OUT}"
    "${PY}" -X utf8 -m training.distill_student \
      --model-path "${STUDENT_MODEL}" \
      --train-data "${TRAIN_DATA}" \
      --output-dir "${OUT}" \
      --mode sft --finetune-type lora \
      --batch-size "${STUDENT_BS}" --gradient-accumulation-steps "${STUDENT_GA}" \
      --epochs "${STUDENT_EPOCHS}" --max-length "${STUDENT_MAX_LEN}" \
      --learning-rate "${LORA_LR}" --save-steps "${SAVE_STEPS}" \
      2>&1 | tee "${OUT}/training_console.log"
    run_eval "${OUT}" lora "Qwen2.5-0.5B-LoRA-SFT"
    ;;
  full_sft)
    OUT="${OUT:-${RUNS}/student_05b_full_sft_v1}"
    mkdir -p "${OUT}"
    "${PY}" -X utf8 -m training.distill_student \
      --model-path "${STUDENT_MODEL}" \
      --train-data "${TRAIN_DATA}" \
      --output-dir "${OUT}" \
      --mode sft --finetune-type full \
      --batch-size "${STUDENT_BS}" --gradient-accumulation-steps "${STUDENT_GA}" \
      --epochs "${STUDENT_EPOCHS}" --max-length "${STUDENT_MAX_LEN}" \
      --learning-rate "${FULL_LR}" --save-steps "${SAVE_STEPS}" \
      2>&1 | tee "${OUT}/training_console.log"
    run_eval "${OUT}" full "Qwen2.5-0.5B-Full-SFT"
    ;;
  forward_kd)
    OUT="${OUT:-${RUNS}/student_05b_forward_kl_kd_v1}"
    mkdir -p "${OUT}"
    "${PY}" -X utf8 -m training.distill_student \
      --model-path "${STUDENT_MODEL}" \
      --train-data "${TRAIN_DATA}" \
      --cache-dir "${LOGITS_DIR}" \
      --output-dir "${OUT}" \
      --mode forward_kl --finetune-type lora \
      --temp "${KD_TEMP}" --alpha "${KD_ALPHA}" \
      --batch-size "${STUDENT_BS}" --gradient-accumulation-steps "${STUDENT_GA}" \
      --epochs "${STUDENT_EPOCHS}" --max-length "${STUDENT_MAX_LEN}" \
      --learning-rate "${LORA_LR}" --save-steps "${SAVE_STEPS}" \
      2>&1 | tee "${OUT}/training_console.log"
    run_eval "${OUT}" lora "Qwen2.5-0.5B-Forward-KL-KD"
    ;;
  reverse_kd)
    OUT="${OUT:-${RUNS}/student_05b_reverse_kl_kd_v1}"
    mkdir -p "${OUT}"
    "${PY}" -X utf8 -m training.distill_student \
      --model-path "${STUDENT_MODEL}" \
      --train-data "${TRAIN_DATA}" \
      --cache-dir "${LOGITS_DIR}" \
      --output-dir "${OUT}" \
      --mode reverse_kl --finetune-type lora \
      --temp "${KD_TEMP}" --alpha "${KD_ALPHA}" \
      --batch-size "${STUDENT_BS}" --gradient-accumulation-steps "${STUDENT_GA}" \
      --epochs "${STUDENT_EPOCHS}" --max-length "${STUDENT_MAX_LEN}" \
      --learning-rate "${LORA_LR}" --save-steps "${SAVE_STEPS}" \
      2>&1 | tee "${OUT}/training_console.log"
    run_eval "${OUT}" lora "Qwen2.5-0.5B-Reverse-KL-KD"
    ;;
  skew_kd)
    OUT="${OUT:-${RUNS}/student_05b_skew_kl_p1_v1}"
    mkdir -p "${OUT}"
    "${PY}" -X utf8 -m training.distill_student \
      --model-path "${STUDENT_MODEL}" \
      --train-data "${TRAIN_DATA}" \
      --cache-dir "${LOGITS_DIR}" \
      --output-dir "${OUT}" \
      --mode skew_kl --finetune-type lora \
      --temp "${KD_TEMP}" --alpha "${KD_ALPHA}" --skew-lam "${SKEW_LAM}" \
      --batch-size "${STUDENT_BS}" --gradient-accumulation-steps "${STUDENT_GA}" \
      --epochs "${STUDENT_EPOCHS}" --max-length "${STUDENT_MAX_LEN}" \
      --learning-rate "${LORA_LR}" --save-steps "${SAVE_STEPS}" \
      2>&1 | tee "${OUT}/training_console.log"
    run_eval "${OUT}" lora "Qwen2.5-0.5B-Skew-KL-P1"
    ;;
  eval)
    RUN_DIR="${2:?usage: eval <run_dir> <lora|full>}"
    FT="${3:?usage: eval <run_dir> <lora|full>}"
    run_eval "${RUN_DIR}" "${FT}" "$(basename "${RUN_DIR}")"
    ;;
  *)
    echo "Usage: bash scripts/run_step3_training.sh {lora_sft|full_sft|forward_kd|reverse_kd|skew_kd|eval}" >&2
    exit 2
    ;;
esac
