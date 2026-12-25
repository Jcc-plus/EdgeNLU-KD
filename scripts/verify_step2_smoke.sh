#!/usr/bin/env bash
# Non-training Step 2 smoke verification suite (runs on AutoDL RTX 4090).
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
chmod +x scripts/run_step2_training.sh
bash -n scripts/run_step2_training.sh

export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
LOG=/root/rivermind-data/runs/step2-prep-gpu-smoke.log

{
  echo "=== 1. TOKENIZER ALIGNMENT ==="
  "$PY" -X utf8 -m training.check_tokenizer_alignment \
    --teacher /root/rivermind-data/models/Qwen2.5-7B-Instruct \
    --student /root/rivermind-data/models/Qwen2.5-0.5B-Instruct \
    --comparison /root/rivermind-data/models/Qwen2.5-1.5B-Instruct \
    --output /root/rivermind-data/runs/step2_tokenizer_alignment.json

  echo "=== 2. PYTEST STEP2 ==="
  "$PY" -m pytest tests/test_step2_pipeline.py

  echo "=== 3. MINIRBT CUDA CKPT + RESUME SMOKE ==="
  rm -rf /root/rivermind-data/runs/smoke_minirbt_ckpt
  "$PY" -X utf8 -m training.train_minirbt \
    --model-path /root/rivermind-data/models/minirbt-h256 \
    --output-dir /root/rivermind-data/runs/smoke_minirbt_ckpt \
    --device cuda --batch-size 16 --epochs 1 --limit 32
  "$PY" -X utf8 -m training.train_minirbt \
    --model-path /root/rivermind-data/models/minirbt-h256 \
    --output-dir /root/rivermind-data/runs/smoke_minirbt_ckpt \
    --device cuda --batch-size 16 --epochs 2 --limit 32 \
    --resume-from /root/rivermind-data/runs/smoke_minirbt_ckpt/last_checkpoint.pt
  "$PY" -X utf8 -m eval.eval_nlu \
    --gold artifacts/datasets/edge_nlu_v1/dev.jsonl \
    --predictions /root/rivermind-data/runs/smoke_minirbt_ckpt/dev_predictions.jsonl \
    --support-ids /root/rivermind-data/runs/smoke_minirbt_ckpt/dev_support_ids.txt \
    --missing-policy fail \
    --output /root/rivermind-data/runs/smoke_minirbt_ckpt/eval_report.json \
    --per-sample-output /root/rivermind-data/runs/smoke_minirbt_ckpt/per_sample.jsonl > /dev/null
  echo "MINIRBT_EVAL_OK"

  echo "=== 4. EXTRACT LOGITS SMOKE (2 SHARDS, VALID_VOCAB=151936) ==="
  rm -rf /root/rivermind-data/runs/smoke_logits_top64
  "$PY" -X utf8 -m training.extract_logits \
    --model-path /root/rivermind-data/models/Qwen2.5-7B-Instruct \
    --train-data artifacts/datasets/edge_nlu_v1/train.jsonl \
    --output-dir /root/rivermind-data/runs/smoke_logits_top64 \
    --allow-unadmitted-smoke --limit 8 --batch-size 4 --shard-size 4 \
    --top-k 64 --temp 2.0 --valid-vocab-size 151936 --spot-check-samples 4

  echo "=== 5. TEACHER LONGEST-SAMPLE DATASET BUILD + VRAM PROBE ==="
  "$PY" -X utf8 - <<'PYEOF'
import json
from pathlib import Path
from transformers import AutoTokenizer
from training.encoding import encode_sft_example

tok = AutoTokenizer.from_pretrained("/root/rivermind-data/models/Qwen2.5-7B-Instruct", local_files_only=True)
rows = [
    json.loads(line)
    for line in Path("artifacts/datasets/edge_nlu_v1/train.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
lens = []
for row in rows:
    ids, _, plen = encode_sft_example(tok, row, max_length=1024)
    lens.append((len(ids), plen, len(ids) - plen, row))
lens.sort(key=lambda x: x[0], reverse=True)
print(
    f"TOTAL_ROWS={len(lens)} MAX_LEN={lens[0][0]} P99={lens[len(lens)//100][0]} "
    f"P95={lens[len(lens)//20][0]} MEDIAN={lens[len(lens)//2][0]} MIN={lens[-1][0]}"
)
print(
    f"MEAN_TOTAL={sum(x[0] for x in lens)/len(lens):.2f} "
    f"MEAN_TARGET={sum(x[2] for x in lens)/len(lens):.2f}"
)
out = Path("/root/rivermind-data/runs/smoke_longest_train.jsonl")
out.write_text("".join(json.dumps(x[3], ensure_ascii=False) + "\n" for x in lens[:4]), encoding="utf-8")
PYEOF

  echo "--- PROBE bs=1 LONGEST ---"
  rm -rf /root/rivermind-data/runs/smoke_teacher_vram_b1
  "$PY" -X utf8 -m training.train_teacher_lora \
    --model-path /root/rivermind-data/models/Qwen2.5-7B-Instruct \
    --train-data /root/rivermind-data/runs/smoke_longest_train.jsonl \
    --output-dir /root/rivermind-data/runs/smoke_teacher_vram_b1 \
    --batch-size 1 --gradient-accumulation-steps 4 --epochs 1 --max-steps 1 \
    --max-length 1024 --logging-steps 1 --save-steps 999

  echo "--- PROBE bs=2 LONGEST ---"
  rm -rf /root/rivermind-data/runs/smoke_teacher_vram_b2
  if "$PY" -X utf8 -m training.train_teacher_lora \
    --model-path /root/rivermind-data/models/Qwen2.5-7B-Instruct \
    --train-data /root/rivermind-data/runs/smoke_longest_train.jsonl \
    --output-dir /root/rivermind-data/runs/smoke_teacher_vram_b2 \
    --batch-size 2 --gradient-accumulation-steps 2 --epochs 1 --max-steps 1 \
    --max-length 1024 --logging-steps 1 --save-steps 999; then
    echo "BS2_LONGEST_OK"
  else
    echo "BS2_LONGEST_FAILED"
  fi

  echo "=== CLEANUP TEMP SMOKE ARTIFACTS CHECK ==="
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
  df -h /root/rivermind-data
  echo "=== ALL_SMOKE_DONE ==="
} > "$LOG" 2>&1

echo "SMOKE_RC=$?"
cat "$LOG"
