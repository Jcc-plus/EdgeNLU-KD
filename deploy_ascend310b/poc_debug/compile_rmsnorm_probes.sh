#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
cd /tmp/edge_nlu_step5_qwen_om_poc/rmsnorm_real_probe
mkdir -p om atc_logs

compile_one() {
  name=$1
  onnx=$2
  shape=$3
  rm -f "om/${name}.om"
  atc --model="onnx/${onnx}.onnx" --framework=5 --output="om/${name}" \
    --soc_version=Ascend310B4 --input_format=ND \
    --input_shape="${shape}" \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error > "atc_logs/${name}.log" 2>&1
  rc=$?
  echo "ATC ${name} rc=${rc}"
  if [ -f fusion_result.json ]; then cp -f fusion_result.json "atc_logs/${name}_fusion_result.json"; fi
  if [ -f "om/${name}.om" ]; then
    ls -l "om/${name}.om"
    sha256sum "om/${name}.om"
  else
    echo "--- tail log ${name} ---"
    tail -40 "atc_logs/${name}.log"
  fi
}

if [ "${1:-all}" = "b2" ]; then
  compile_one probe_b2_reducemean probe_b2_reducemean "x:1,64,896"
  exit 0
fi
if [ "${1:-all}" = "all" ]; then
  compile_one probe_a_rmsnorm_full probe_a_rmsnorm_full "x:1,64,896"
  compile_one probe_b_rms_denom probe_b_rms_denom "x:1,64,896"
  compile_one probe_c_broadcast_div probe_c_broadcast_div "x:1,64,896;rms:1,64,1"
else
  compile_one "$1" "$1" "$2"
fi