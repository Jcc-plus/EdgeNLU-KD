#!/usr/bin/env bash

# Read-only Step 2 baseline probe for the AutoDL/智川云 GPU instance.

set -u

section() {
  printf '\n===== %s =====\n' "$1"
}

run_cmd() {
  printf '\n$'
  printf ' %q' "$@"
  printf '\n'
  if command -v "$1" >/dev/null 2>&1; then
    "$@" 2>&1 || printf '[exit %s]\n' "$?"
  else
    printf '[not found: %s]\n' "$1"
  fi
}

run_shell() {
  printf '\n$ %s\n' "$1"
  bash -o pipefail -c "$1" 2>&1 || printf '[exit %s]\n' "$?"
}

section "Host and OS"
run_cmd date -Is
run_cmd hostname
run_cmd uname -a
run_cmd cat /etc/os-release
run_cmd id
run_cmd whoami

section "CPU and memory"
run_cmd lscpu
run_cmd free -h
run_cmd swapon --show

section "Storage"
run_cmd df -hT
run_cmd lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT
run_shell 'df -hT / /root /root/rivermind-data /root/autodl-tmp 2>&1 || true'
run_shell 'ls -ld /root/rivermind-data /root/autodl-tmp 2>&1 || true'
run_shell 'du -sh /root/rivermind-data /root/.cache /root/autodl-tmp 2>/dev/null || true'
run_shell 'cat /etc/fstab 2>/dev/null || true'

section "NVIDIA GPU"
run_cmd nvidia-smi
run_cmd nvidia-smi -L
run_shell "nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,pci.bus_id,compute_mode,utilization.gpu,temperature.gpu,power.limit --format=csv,noheader"
run_cmd nvidia-smi topo -m

section "CUDA and compilers"
run_cmd nvcc --version
run_cmd which nvcc gcc g++ cmake ninja git make
run_cmd gcc --version
run_cmd g++ --version
run_cmd cmake --version
run_cmd git --version
run_shell 'env | grep -E "^(CUDA|CUDNN|NVIDIA|CONDA|VIRTUAL_ENV|PATH|LD_LIBRARY_PATH)=" | sort'

section "Python and PyTorch"
run_cmd which python python3 pip pip3
run_cmd python --version
run_cmd python3 --version
run_shell 'python - <<'"'"'PY'"'"'
import importlib.util
import os
import platform

print("executable", os.sys.executable)
print("python", platform.python_version())
modules = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "flash_attn",
    "triton",
    "bitsandbytes",
    "safetensors",
    "huggingface_hub",
    "onnx",
    "onnxruntime",
    "llama_cpp",
)
for name in modules:
    print(f"{name}_installed", bool(importlib.util.find_spec(name)))

import torch

print("torch", torch.__version__)
print("torch_cuda", torch.version.cuda)
print("cudnn", torch.backends.cudnn.version())
print("cuda_available", torch.cuda.is_available())
print("cuda_device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    print("device_name", torch.cuda.get_device_name(0))
    print("compute_capability", torch.cuda.get_device_capability(0))
    print("total_memory_bytes", total_bytes)
    print("free_memory_bytes", free_bytes)
    print("multi_processor_count", props.multi_processor_count)
    print("torch_bf16_supported", torch.cuda.is_bf16_supported())
PY'

section "Installed package versions"
run_shell 'python -m pip show torch transformers accelerate peft datasets flash-attn triton bitsandbytes safetensors huggingface-hub 2>/dev/null | grep -E "^(Name|Version|Location):" || true'

section "Caches and project paths"
run_shell 'for p in /root/.cache/huggingface /root/.cache/torch /root/rivermind-data /root/autodl-tmp; do if [ -e "$p" ]; then du -sh "$p" 2>/dev/null; else echo "MISSING $p"; fi; done'

section "Probe complete"
printf 'Read-only AutoDL environment probe finished.\n'
