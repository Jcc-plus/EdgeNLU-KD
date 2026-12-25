#!/usr/bin/env bash
# Step 3 CPU unit tests + GPU smoke suite (RTX 4090, Train subsets + Dev mini-eval only).
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
LOG_DIR=artifacts/logs/2026-12-24
mkdir -p "${LOG_DIR}"
LOG=${LOG_DIR}/step3-smoke-verification.log
SMOKE_ROOT=/root/rivermind-data/runs/step3_smoke

chmod +x scripts/run_step3_training.sh scripts/verify_step3_smoke.sh

export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set +e
(
  set -e
  echo "=== 1. SYNTAX & UNIT TESTS (STEP3 + FULL REGRESSION) ==="
  bash -n scripts/run_step3_training.sh
  "${PY}" -m pytest tests/test_step3_kd.py -v
  "${PY}" -m pytest tests/ -q

  echo "=== 1.5 GPU FAST-SDPA + SELECTED-HEAD EQUIVALENCE CHECK ==="
  "${PY}" - <<'PYEOF'
import json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from training.encoding import encode_sft_example
from training.fast_attention import enable_fast_gqa_sdpa

path = "/root/rivermind-data/models/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
tok.padding_side = "right"
tok.pad_token = tok.eos_token

rows = [json.loads(l) for l in open("artifacts/datasets/edge_nlu_v1/train.jsonl", encoding="utf-8")][:4]
enc = [encode_sft_example(tok, r, max_length=1024) for r in rows]
w = max(len(e[0]) for e in enc)
ii = torch.full((len(enc), w), tok.pad_token_id, dtype=torch.long)
am = torch.zeros((len(enc), w), dtype=torch.long)
lb = torch.full((len(enc), w), -100, dtype=torch.long)
for i, (ids, lab, _) in enumerate(enc):
    ii[i, :len(ids)] = torch.tensor(ids)
    am[i, :len(ids)] = 1
    lb[i, :len(lab)] = torch.tensor(lab)
ii, am, lb = ii.cuda(), am.cuda(), lb.cuda()

m_eager = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
m_sdpa = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    out_eager = m_eager(input_ids=ii, attention_mask=am).logits[:, :-1].float()
    out_stock = m_sdpa(input_ids=ii, attention_mask=am).logits[:, :-1].float()
    orig = enable_fast_gqa_sdpa()
    try:
        out_fast = m_sdpa(input_ids=ii, attention_mask=am).logits[:, :-1].float()
    finally:
        from training.fast_attention import disable_fast_gqa_sdpa
        disable_fast_gqa_sdpa(orig)

mask = lb[:, 1:] != -100
t = lb[:, 1:][mask]
ce_eager = F.cross_entropy(out_eager[mask], t).item()
ce_stock = F.cross_entropy(out_stock[mask], t).item()
ce_fast = F.cross_entropy(out_fast[mask], t).item()
diff_fast_eager = (out_fast[mask] - out_eager[mask]).abs().max().item()
print(f"ATTN_EQUIV ce_eager={ce_eager:.5f} ce_stock_sdpa={ce_stock:.5f} ce_fast={ce_fast:.5f} max_logit_diff_fast_vs_eager={diff_fast_eager:.5f}")
assert abs(ce_fast - ce_eager) < 0.01, f"fast SDPA diverges from eager: {ce_fast} vs {ce_eager}"
assert abs(ce_stock - ce_eager) < 0.01, "stock SDPA diverges from eager"
print("GPU_EQUIVALENCE_OK")
PYEOF

  echo "=== 2. GPU SMOKE RUNS (512 stratified-random Train samples, 1 epoch) ==="
  for spec in \
    "lora_sft|sft|lora|1e-4" \
    "full_sft|sft|full|2e-5" \
    "forward_kd|forward_kl|lora|1e-4" \
    "reverse_kd|reverse_kl|lora|1e-4"; do
    IFS='|' read -r name mode ft lr <<< "${spec}"
    OUT="${SMOKE_ROOT}/${name}"
    rm -rf "${OUT}"
    mkdir -p "${OUT}"
    echo "--- SMOKE_TRAIN ${name} (${mode}, ${ft}) ---"
    extra=()
    if [[ "${mode}" != "sft" ]]; then
      extra+=(--cache-dir /root/rivermind-data/kd_cache/teacher_e1_top64_t2_v1 --temp 2.0 --alpha 0.5 --allow-cache-subset)
    fi
    "${PY}" -X utf8 -m training.distill_student \
      --model-path /root/rivermind-data/models/Qwen2.5-0.5B-Instruct \
      --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
      --output-dir "${OUT}" \
      --mode "${mode}" --finetune-type "${ft}" \
      --limit 512 --shuffle-subset \
      --batch-size 8 --gradient-accumulation-steps 2 \
      --epochs 1 --max-length 1024 \
      --learning-rate "${lr}" --logging-steps 4 --save-steps 0 \
      "${extra[@]}" 2>&1 | tee "${OUT}/training_console.log"

    echo "--- SMOKE_DEV_EVAL ${name} (96 Dev samples, verifies checkpoint reload & eval speed) ---"
    eval_extra=()
    if [[ "${ft}" == "lora" ]]; then
      eval_extra+=(--model-path /root/rivermind-data/models/Qwen2.5-0.5B-Instruct --adapter-path "${OUT}/final_adapter")
    else
      eval_extra+=(--model-path "${OUT}/final_model")
    fi
    "${PY}" -X utf8 -m training.eval_student_zero_shot \
      "${eval_extra[@]}" \
      --model-id "smoke-${name}" \
      --dev-data artifacts/datasets/edge_nlu_v1/dev.jsonl \
      --output-dir "${OUT}/dev_eval_smoke96" \
      --batch-size 32 --max-new-tokens 128 --limit 96 \
      2>&1 | tee "${OUT}/dev_eval_console.log"
  done

  echo "=== 3. EXTRA SMOKE: FULL-PARAM KD 1 STEP (verifies full+KD code path) ==="
  OUT_FULL_KD="${SMOKE_ROOT}/full_reverse_kd_step1"
  rm -rf "${OUT_FULL_KD}"
  "${PY}" -X utf8 -m training.distill_student \
    --model-path /root/rivermind-data/models/Qwen2.5-0.5B-Instruct \
    --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
    --cache-dir /root/rivermind-data/kd_cache/teacher_e1_top64_t2_v1 \
    --output-dir "${OUT_FULL_KD}" \
    --mode reverse_kl --finetune-type full \
    --limit 32 --shuffle-subset --allow-cache-subset \
    --max-steps 1 --batch-size 8 --gradient-accumulation-steps 2 \
    --learning-rate 2e-5 --logging-steps 1 --save-steps 0

  echo "=== 4. LOCKED-TEST GUARD NEGATIVE TEST (must exit non-zero) ==="
  if "${PY}" -X utf8 -m training.eval_student_zero_shot \
    --model-path /root/rivermind-data/models/Qwen2.5-0.5B-Instruct \
    --dev-data artifacts/datasets/edge_nlu_v1/locked_test.jsonl \
    --output-dir "${SMOKE_ROOT}/forbidden_guard_test" \
    --limit 1 2>"${SMOKE_ROOT}/locked_guard_stderr.txt"; then
    echo "ERROR: Locked Test guard did not trigger" >&2
    exit 1
  else
    echo "LOCKED_TEST_GUARD_OK: $(cat "${SMOKE_ROOT}/locked_guard_stderr.txt")"
  fi

  echo "=== 5. SUMMARY TABLE ==="
  "${PY}" - <<'PYEOF'
import json
from pathlib import Path
root = Path("/root/rivermind-data/runs/step3_smoke")
# Build a second summary showing true 10k-sample full-epoch projection per candidate:
for name in ["lora_sft", "full_sft", "forward_kd", "reverse_kd"]:
    cfg = json.loads((root / name / "training_run_config.json").read_text(encoding="utf-8"))
    sps = cfg["seconds_per_optimizer_step"]
    eff_bs = cfg["training"]["effective_batch_size"]
    steps_10k = -(-10000 // eff_bs)
    print(f"PROJECT_10K_1EPOCH {name}: steps={steps_10k} s_per_step={sps:.3f} est_train_minutes={sps*steps_10k/60:.2f}")
for d in sorted(root.glob("*/dev_eval_smoke*/eval_summary.json")):
    ev = json.loads(d.read_text(encoding="utf-8"))
    est_500_eval = 500.0 / ev["requests_per_second"] if ev.get("requests_per_second") else None
    print(f"EVAL_SPEED {d.parent.parent.name}: rps={ev['requests_per_second']:.2f} est_500_eval_s={est_500_eval:.1f} json_ok={ev['json_parse_success_rate']} slot_f1={ev['slot_micro_f1']}")
for name in ["lora_sft", "full_sft", "forward_kd", "reverse_kd", "full_reverse_kd_step1"]:
    cfg = json.loads((root / name / "training_run_config.json").read_text(encoding="utf-8"))
    row = {
        "name": name,
        "steps": cfg["global_steps"],
        "train_runtime_s": round(cfg["train_runtime_seconds"], 2),
        "s_per_opt_step": round(cfg["seconds_per_optimizer_step"], 4),
        "train_loss": round(cfg["train_metrics"]["train_loss"], 4),
        "peak_alloc_gib": round(cfg["gpu_peak_allocated_bytes"] / 1024**3, 2),
        "peak_reserved_gib": round(cfg["gpu_peak_reserved_bytes"] / 1024**3, 2),
        "align_samples": cfg["alignment"].get("verified_samples"),
        "align_exact": cfg["alignment"].get("all_target_ids_exact_match"),
    }
    print("SMOKE_METRIC " + json.dumps(row))
PYEOF
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
  df -h /root/rivermind-data
  echo "=== ALL_STEP3_SMOKE_DONE ==="
) > "${LOG}" 2>&1
RC=$?
set -e
cat "${LOG}"
exit "${RC}"
