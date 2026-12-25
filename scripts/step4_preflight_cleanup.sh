#!/usr/bin/env bash
set -euo pipefail

echo "=== STEP4 PREFLIGHT & CLEANUP START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "--- nvidia-smi ---"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader

echo "--- df before ---"
df -h / /root/rivermind-data

TARGETS=(
  /root/rivermind-data/runs/step3_smoke
  /root/rivermind-data/runs/smoke_*
  /root/rivermind-data/runs/teacher_lora_e1_b2_ga8_v1_invalid_1step
  /root/rivermind-data/runs/teacher_lora_e1_v2_stopped_b1
  /root/rivermind-data/runs/dev_qwen25_*_smoke
  /root/rivermind-data/runs/teacher_lora_e1_b2_ga8_v2/checkpoints
)

shopt -s nullglob
for pattern in "${TARGETS[@]}"; do
  for path in $pattern; do
    if [[ -e "$path" ]]; then
      echo "REMOVING: $path"
      du -sh "$path" || true
      rm -rf "$path"
    fi
  done
done

for archive in /root/rivermind-data/releases/*.tar.gz; do
  if [[ -f "$archive" ]]; then
    echo "REMOVING backed-up archive: $archive"
    ls -lh "$archive"
    rm -f "$archive"
  fi
done
shopt -u nullglob

echo "--- df after ---"
df -h / /root/rivermind-data

echo "--- preserved runs ---"
ls -lh /root/rivermind-data/runs || true
echo "--- preserved models ---"
ls -lh /root/rivermind-data/models || true
echo "--- preserved kd_cache ---"
ls -lh /root/rivermind-data/kd_cache || true

mkdir -p /root/rivermind-data/tools /root/rivermind-data/quant/gguf /root/rivermind-data/quant/imatrix /root/rivermind-data/quant/qat /root/rivermind-data/deploy/ascend310b /root/rivermind-data/EdgeNLU-KD/artifacts/logs/2026-12-25
echo "=== STEP4 PREFLIGHT & CLEANUP DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
