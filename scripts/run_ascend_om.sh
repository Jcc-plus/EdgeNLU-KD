#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
OUT_DIR=/root/rivermind-data/deploy/ascend310b
ONNX_STATIC=/root/rivermind-data/runs/dev_minirbt_h256_e30/onnx_static192/minirbt_h256_static192.onnx
INSTALL_DIR=/tmp/ascend_install
INSTALLER=/tmp/Ascend-cann-toolkit_7.0.RC1_linux-x86_64.run
CANN_URL="https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%207.0.RC1/Ascend-cann-toolkit_7.0.RC1_linux-x86_64.run?response-content-type=application/octet-stream"
PY39_PREFIX=/tmp/cann_py39

mkdir -p "$OUT_DIR"

echo "=== ASCEND CANN 7.0.RC1 OM CROSS-COMPILE START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
df -h / /root/rivermind-data

if [[ ! -f "$ONNX_STATIC" ]]; then
  echo "ERROR: static ONNX not found: $ONNX_STATIC" >&2
  exit 2
fi

if [[ ! -x "$PY39_PREFIX/bin/python3" ]]; then
  echo "--- Creating isolated Python 3.9 env at $PY39_PREFIX ---"
  if [[ -x /opt/conda/bin/conda ]]; then
    /opt/conda/bin/conda create -y -p "$PY39_PREFIX" python=3.9 pip \
      --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
      -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free || \
    /opt/conda/bin/conda create -y -p "$PY39_PREFIX" python=3.9 pip
  else
    echo "ERROR: /opt/conda/bin/conda not found" >&2
    exit 2
  fi
fi

export PATH="$PY39_PREFIX/bin:$PATH"
echo "Using python3: $(which python3) ($(python3 --version))"

echo "--- Installing CANN atc Python deps into $PY39_PREFIX ---"
"$PY39_PREFIX/bin/pip" install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
  attrs "numpy<2" decorator sympy cffi pyyaml pathlib2 psutil protobuf==3.20.3 scipy requests absl-py

if [[ ! -f "$INSTALL_DIR/ascend-toolkit/set_env.sh" ]]; then
  if [[ ! -s "$INSTALLER" ]]; then
    echo "--- Downloading CANN 7.0.RC1 installer to /tmp ---"
    curl -fL --retry 3 --retry-delay 5 "$CANN_URL" -o "$INSTALLER"
  else
    echo "--- Reusing already-downloaded installer ---"
    ls -lh "$INSTALLER"
  fi
  chmod +x "$INSTALLER"

  echo "--- Installing CANN 7.0.RC1 quietly into $INSTALL_DIR ---"
  mkdir -p "$INSTALL_DIR"
  "$INSTALLER" --install --quiet --install-path="$INSTALL_DIR"
  rm -f "$INSTALLER"
fi

set +u
source "$INSTALL_DIR/ascend-toolkit/set_env.sh"
set -u
export PATH="$PY39_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$INSTALL_DIR/ascend-toolkit/7.0.RC1/runtime/lib64/stub/x86_64:$INSTALL_DIR/ascend-toolkit/latest/x86_64-linux/devlib/x86_64:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

which atc
atc --version || true

echo "--- Compiling minirbt_h256_static192.onnx -> Ascend310B4 FP16 .om ---"
if atc \
  --model="$ONNX_STATIC" \
  --framework=5 \
  --output="$OUT_DIR/minirbt_h256_fp16" \
  --soc_version=Ascend310B4 \
  --input_format=ND \
  --input_shape="input_ids:1,192;attention_mask:1,192;token_type_ids:1,192" \
  --precision_mode=force_fp16 \
  --log=error > "$OUT_DIR/atc_fp16.log" 2>&1; then
  echo "ATC force_fp16 SUCCEEDED"
  echo "force_fp16" > "$OUT_DIR/fp16_precision_mode.txt"
else
  echo "ATC force_fp16 failed, retrying with allow_fp32_to_fp16..."
  tail -n 30 "$OUT_DIR/atc_fp16.log" || true
  if atc \
    --model="$ONNX_STATIC" \
    --framework=5 \
    --output="$OUT_DIR/minirbt_h256_fp16" \
    --soc_version=Ascend310B4 \
    --input_format=ND \
    --input_shape="input_ids:1,192;attention_mask:1,192;token_type_ids:1,192" \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error > "$OUT_DIR/atc_fp16_allow.log" 2>&1; then
    echo "ATC allow_fp32_to_fp16 SUCCEEDED"
    echo "allow_fp32_to_fp16" > "$OUT_DIR/fp16_precision_mode.txt"
  else
    echo "ATC FP16 FAILED"
    tail -n 40 "$OUT_DIR/atc_fp16_allow.log" || true
  fi
fi

echo "--- Checking outputs ---"
ls -lh "$OUT_DIR"
if [[ -f "$OUT_DIR/minirbt_h256_fp16.om" ]]; then
  sha256sum "$OUT_DIR/minirbt_h256_fp16.om" | tee "$OUT_DIR/om_sha256.txt"
fi

echo "--- Checking AMCT availability ---"
find "$INSTALL_DIR/ascend-toolkit" -maxdepth 4 -iname "*amct*" 2>/dev/null | head -n 20 || true
echo "=== ASCEND CANN 7.0.RC1 OM CROSS-COMPILE DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
