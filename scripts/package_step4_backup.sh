#!/usr/bin/env bash
set -euo pipefail

STAGE=/root/rivermind-data/releases/step4_final
mkdir -p "$STAGE"
chmod 644 /root/rivermind-data/deploy/ascend310b/minirbt_h256_fp16.om 2>/dev/null || true

echo "=== PACKAGING STEP 3 & STEP 4 DELIVERABLES: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

tar -czf "$STAGE/minirbt_h256_e30_artifacts.tar.gz" \
  -C /root/rivermind-data/runs dev_minirbt_h256_e30/best_model.pt \
  dev_minirbt_h256_e30/training_report.json \
  dev_minirbt_h256_e30/best_metrics.json \
  dev_minirbt_h256_e30/dev_eval_report.json \
  dev_minirbt_h256_e30/dev_per_sample.jsonl \
  dev_minirbt_h256_e30/dev_predictions.jsonl \
  dev_minirbt_h256_e30/dev_support_ids.txt \
  dev_minirbt_h256_e30/onnx_dynamic \
  dev_minirbt_h256_e30/onnx_static192

tar -czf "$STAGE/simpo_artifacts.tar.gz" \
  -C /root/rivermind-data/runs \
  simpo_mining_reverse_kd_v1 \
  student_05b_reverse_kl_simpo_v1/training_run_config.json \
  student_05b_reverse_kl_simpo_v1/trainer_log_history.json \
  student_05b_reverse_kl_simpo_v1/dev_eval \
  student_05b_reverse_kl_simpo_v2/training_run_config.json \
  student_05b_reverse_kl_simpo_v2/trainer_log_history.json \
  student_05b_reverse_kl_simpo_v2/dev_eval \
  student_05b_reverse_kl_simpo_v3 \
  mother_05b_best_merged/merge_report.json

tar -czf "$STAGE/step4_dev_quant.tar.gz" \
  -C /root/rivermind-data/runs step4_dev_quant \
  -C /root/rivermind-data/quant/qat qat_grid_alignment_report.json \
  run_qat_q4_0/training_run_config.json \
  run_qat_q4_0/trainer_log_history.json \
  run_matched_fp16_ctrl/training_run_config.json \
  run_matched_fp16_ctrl/trainer_log_history.json \
  run_qat_q4_0_gentle/training_run_config.json \
  run_qat_q4_0_gentle/trainer_log_history.json \
  run_matched_fp16_ctrl_gentle/training_run_config.json \
  run_matched_fp16_ctrl_gentle/trainer_log_history.json

tar -czf "$STAGE/step4_locked_test.tar.gz" \
  -C /root/rivermind-data/runs step4_locked_test

tar -czf "$STAGE/step4_cloud_logs.tar.gz" \
  -C /root/rivermind-data/EdgeNLU-KD/artifacts/logs 2026-12-25

# Build exact SHA-256 manifest of every file we will download directly.
cd "$STAGE"
sha256sum \
  minirbt_h256_e30_artifacts.tar.gz \
  simpo_artifacts.tar.gz \
  step4_dev_quant.tar.gz \
  step4_locked_test.tar.gz \
  step4_cloud_logs.tar.gz \
  /root/rivermind-data/quant/gguf/05b_best_f16.gguf \
  /root/rivermind-data/quant/gguf/05b_best_q8_0.gguf \
  /root/rivermind-data/quant/gguf/05b_best_q4_k_m.gguf \
  /root/rivermind-data/quant/gguf/05b_best_q4_k_m_imatrix.gguf \
  /root/rivermind-data/quant/gguf/05b_best_q4_0.gguf \
  /root/rivermind-data/quant/gguf/05b_qat_q4_0_to_q4_0.gguf \
  /root/rivermind-data/quant/gguf/15b_base_q4_k_m.gguf \
  /root/rivermind-data/quant/imatrix/imatrix.dat \
  /root/rivermind-data/runs/dev_minirbt_h256_e30/onnx_dynamic/minirbt_h256.onnx \
  /root/rivermind-data/runs/dev_minirbt_h256_e30/onnx_static192/minirbt_h256_static192.onnx \
  /root/rivermind-data/deploy/ascend310b/minirbt_h256_fp16.om \
  /root/rivermind-data/deploy/ascend310b/atc_fp16.log \
  /root/rivermind-data/EdgeNLU-KD/results/frozen_runs.json \
  > "$STAGE/backup_manifest.sha256"

ls -lh "$STAGE"
cat "$STAGE/backup_manifest.sha256"
echo "=== PACKAGING DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
