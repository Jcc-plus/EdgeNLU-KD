#!/usr/bin/env bash

# Read-only Step 0 inventory for Ascend 310B and TW-T600/Jetson-class boards.
# The script prints findings only; it does not install or change system state.

set -u

platform="${1:-auto}"

if [ "$platform" = "auto" ]; then
  if command -v npu-smi >/dev/null 2>&1 || [ -d /usr/local/Ascend ]; then
    platform="ascend"
  elif command -v tegrastats >/dev/null 2>&1 || [ -r /etc/nv_tegra_release ]; then
    platform="twt600"
  else
    printf 'Unable to detect a supported platform. Run with: %s ascend|twt600\n' "$0" >&2
    exit 2
  fi
fi

case "$platform" in
  ascend|twt600) ;;
  *)
    printf 'Unknown platform: %s\nRun with: %s ascend|twt600\n' "$platform" "$0" >&2
    exit 2
    ;;
esac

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
printf 'selected_platform=%s\n' "$platform"
run_cmd date -Is
run_cmd hostname
run_cmd uname -a
run_cmd cat /etc/os-release
run_cmd whoami

section "CPU and memory"
run_cmd lscpu
run_cmd free -h
run_cmd cat /proc/meminfo
run_cmd getconf PAGESIZE

section "Storage and mounts"
run_cmd df -hT
run_cmd lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT
run_cmd cat /etc/fstab

section "Swap and process limits"
run_cmd swapon --show
run_cmd ulimit -a

section "Thermal zones"
found_thermal=0
for zone in /sys/class/thermal/thermal_zone*; do
  if [ -d "$zone" ]; then
    found_thermal=1
    zone_type="unknown"
    zone_temp="unreadable"
    [ -r "$zone/type" ] && zone_type="$(cat "$zone/type" 2>/dev/null)"
    [ -r "$zone/temp" ] && zone_temp="$(cat "$zone/temp" 2>/dev/null)"
    printf '%s type=%s temp_raw=%s\n' "$zone" "$zone_type" "$zone_temp"
  fi
done
if [ "$found_thermal" -eq 0 ]; then
  printf '[no /sys/class/thermal/thermal_zone* entries]\n'
fi

section "CPU frequency controls"
for path in \
  /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver \
  /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor \
  /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq \
  /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq \
  /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq \
  /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq \
  /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq; do
  if [ -r "$path" ]; then
    printf '%s=%s\n' "$path" "$(cat "$path" 2>/dev/null)"
  fi
done

section "Toolchain"
run_cmd which git make ninja g++ gcc cmake python3 pip3
run_cmd git --version
run_cmd make --version
run_cmd g++ --version
run_cmd cmake --version
run_cmd python3 --version

if [ "$platform" = "ascend" ]; then
  section "Ascend/CANN"
  run_shell 'ls -la /usr/local/Ascend 2>/dev/null || true'
  run_shell 'for f in /usr/local/Ascend/ascend-toolkit/latest/version.cfg /usr/local/Ascend/ascend-toolkit/latest/*/version.info; do [ -r "$f" ] && { printf -- "--- %s\n" "$f"; cat "$f"; }; done'
  run_shell 'if [ -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; fi; command -v atc; atc --help 2>&1 | head -20'
  run_cmd npu-smi info
  run_cmd npu-smi info -t product -i 0 -c 0
  run_cmd npu-smi info -t board -i 0 -c 0
  run_cmd npu-smi info -t memory -i 0 -c 0
  run_cmd npu-smi info -t usages -i 0 -c 0
  run_cmd npu-smi info -t health -i 0 -c 0
  run_cmd npu-smi info -t power -i 0 -c 0
  run_cmd npu-smi info -t temp -i 0 -c 0
  run_cmd npu-smi info -t nve-level -i 0 -c 0
  run_cmd npu-smi info -t cpu-num-cfg -i 0 -c 0
else
  section "TW-T600 / Jetson platform"
  run_shell 'cat /etc/nv_tegra_release 2>/dev/null | head -n 1 || true'
  run_cmd cat /etc/nv_boot_control.conf
  run_shell 'tr -d "\0" < /proc/device-tree/model 2>/dev/null || true'
  run_shell 'tr "\0" "\n" < /proc/device-tree/compatible 2>/dev/null || true'
  run_shell 'dpkg -l 2>/dev/null | grep -Ei "nvidia-l4t|tensorrt|cuda-toolkit" | head -n 100 || true'
  run_cmd nvcc --version
  run_cmd nvpmodel -q
  run_cmd nvpmodel -q --verbose
  run_cmd trtexec --version
  run_cmd which trtexec jetson_clocks nvidia-smi

  section "TW-T600 / Jetson clock and accelerator nodes"
  run_shell 'for p in /sys/devices/gpu.0/devfreq/*; do [ -d "$p" ] || continue; printf -- "--- %s\n" "$p"; for f in available_frequencies cur_freq min_freq max_freq governor; do [ -r "$p/$f" ] && printf "%s=%s\n" "$f" "$(cat "$p/$f")"; done; done'
  run_shell 'ls -1 /dev/nvhost* /dev/nvgpu* 2>/dev/null || true'
  run_shell 'cat /sys/devices/system/cpu/online 2>/dev/null || true'

  section "Telemetry sample"
  if command -v tegrastats >/dev/null 2>&1; then
    run_shell 'timeout 3s tegrastats --interval 1000 2>&1 | head -n 4 || true'
  else
    printf '[tegrastats not found]\n'
  fi
fi

section "Probe complete"
printf 'Attach this complete output to the Step 0 environment record.\n'
