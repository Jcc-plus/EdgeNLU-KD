#!/usr/bin/env bash
# Sequential Step 3 P0 suite: pytest gate -> lora_sft -> full_sft -> forward_kd -> reverse_kd.
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-/root/rivermind-data/venvs/edge_nlu/bin/python}"

echo "=== PYTEST GATE ==="
"${PY}" -m pytest tests/ -q

echo "=== 1/4 LORA SFT ==="
bash scripts/run_step3_training.sh lora_sft

echo "=== 2/4 FULL SFT ==="
bash scripts/run_step3_training.sh full_sft

echo "=== 3/4 FORWARD-KL KD (LoRA) ==="
bash scripts/run_step3_training.sh forward_kd

echo "=== 4/4 REVERSE-KL KD (LoRA) ==="
bash scripts/run_step3_training.sh reverse_kd

echo "=== STEP3 P0 DEV SUMMARY ==="
"${PY}" - <<'PYEOF'
import json
from pathlib import Path

runs_root = Path("/root/rivermind-data/runs")
names = [
    "student_05b_lora_sft_v1",
    "student_05b_full_sft_v1",
    "student_05b_forward_kl_kd_v1",
    "student_05b_reverse_kl_kd_v1",
]
rows = []
for name in names:
    ev_path = runs_root / name / "dev_eval" / "eval_summary.json"
    tr_path = runs_root / name / "training_run_config.json"
    if not ev_path.is_file():
        continue
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    rows.append(
        {
            "run": name,
            "em_percent": round(ev["overall_em_percent"], 2),
            "id_em_percent": round(ev["id_em_percent"], 2) if ev["id_em_percent"] is not None else None,
            "slot_f1_percent": round(ev["slot_micro_f1"] * 100.0, 2),
            "json_ok_percent": round(ev["json_parse_success_rate"] * 100.0, 2),
            "schema_ok_percent": round(ev["schema_valid_rate"] * 100.0, 2),
            "train_s": round(tr["train_runtime_seconds"], 1),
            "peak_alloc_gib": round(tr["gpu_peak_allocated_bytes"] / 1024**3, 2),
        }
    )
print(json.dumps(rows, ensure_ascii=False, indent=2))
PYEOF

echo "=== STEP3_P0_ALL_DONE ==="
