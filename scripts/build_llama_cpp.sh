#!/usr/bin/env bash
set -euo pipefail

PY=/root/rivermind-data/venvs/edge_nlu/bin/python
TOOLS_DIR=/root/rivermind-data/tools
LLAMA_DIR="$TOOLS_DIR/llama.cpp"
export PYTHONUNBUFFERED=1

echo "=== BUILD LLAMA.CPP START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
if [[ ! -f "$TOOLS_DIR/llama_cpp_src.tar.gz" ]]; then
  echo "ERROR: missing $TOOLS_DIR/llama_cpp_src.tar.gz" >&2
  exit 2
fi

if [[ ! -d "$LLAMA_DIR" ]]; then
  tar -xzf "$TOOLS_DIR/llama_cpp_src.tar.gz" -C "$TOOLS_DIR"
fi

echo "--- Expose exact cloned gguf-py via site-packages .pth without touching torch/numpy ---"
SITE_PKG="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
echo "$LLAMA_DIR/gguf-py" > "$SITE_PKG/llama_cpp_gguf.pth"
"$PY" -c "import gguf; print('gguf:', gguf.__file__)"

# Verify convert_hf_to_gguf.py imports cleanly; install tiny missing deps if needed from Tsinghua.
if ! "$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" --help >/dev/null 2>&1; then
  echo "convert_hf_to_gguf.py missing a helper dep; inspecting..."
  "$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" --help || true
  "$PY" -m pip install --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple pyyaml sentencepiece protobuf mistral-common || true
  "$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" --help >/dev/null
fi

echo "--- Configure & build CUDA sm_89 binaries ---"
cd "$LLAMA_DIR"
cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=ON
cmake --build build --target llama-quantize llama-imatrix llama-server llama-completion -j 8

echo "--- Built binaries ---"
ls -lh build/bin/llama-quantize build/bin/llama-imatrix build/bin/llama-server build/bin/llama-completion
build/bin/llama-quantize --version || true
build/bin/llama-server --version || true
echo "=== BUILD LLAMA.CPP DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
