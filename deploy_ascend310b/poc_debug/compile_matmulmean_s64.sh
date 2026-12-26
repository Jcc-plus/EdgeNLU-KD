#!/usr/bin/env bash
# Step 6: compile the MatMul-mean static-S64 candidate with the exact ATC flags
# recovered from the original S64 OM metadata (atc_cmdline attribute).
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
set -u
WORK=/tmp/edge_nlu_step5_qwen_om_poc/matmulmean_fix
cd "$WORK" || exit 1
rm -f qwen25_05b_l2_static_s64_matmulmean.om
echo "=== STEP6 MATMULMEAN ATC COMPILE START ==="
date -u +%Y-%m-%dT%H:%M:%SZ
atc \
  --model=qwen25_05b_l2_static_s64_matmulmean.onnx \
  --framework=5 \
  --output=qwen25_05b_l2_static_s64_matmulmean \
  --soc_version=Ascend310B4 \
  --input_format=ND \
  --precision_mode=allow_fp32_to_fp16 \
  --log=error > atc_logs/compile_matmulmean.log 2>&1
rc=$?
date -u +%Y-%m-%dT%H:%M:%SZ
echo "ATC_RC=${rc}"
if [ -f fusion_result.json ]; then
  cp -f fusion_result.json atc_logs/fusion_result_matmulmean.json
fi
if [ -f qwen25_05b_l2_static_s64_matmulmean.om ]; then
  ls -l qwen25_05b_l2_static_s64_matmulmean.om
  sha256sum qwen25_05b_l2_static_s64_matmulmean.om
  echo "ATC_MATMULMEAN_OK"
else
  echo "ATC_MATMULMEAN_NO_OM"
  tail -80 atc_logs/compile_matmulmean.log
fi
exit "$rc"