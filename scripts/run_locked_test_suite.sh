#!/usr/bin/env bash
set -euo pipefail

cd /root/rivermind-data/EdgeNLU-KD
PY=/root/rivermind-data/venvs/edge_nlu/bin/python
OUT_ROOT=/root/rivermind-data/runs/step4_locked_test
MANIFEST=results/frozen_runs.json
export PYTHONUNBUFFERED=1

echo "=== STEP 4: FREEZE MANIFEST ==="
mkdir -p results
"$PY" scripts/build_frozen_manifest.py --output "$MANIFEST"

echo "=== STEP 4: SINGLE LOCKED TEST (n=800) START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"$PY" -m eval.run_locked_test \
  --manifest "$MANIFEST" \
  --output-root "$OUT_ROOT"

echo "=== STEP 4: 4 PRE-REGISTERED CONFIRMATORY COMPARISONS (HOLM α=0.05, 10k BOOTSTRAP) ==="
"$PY" -c "
import json
from pathlib import Path
m = json.loads(Path('$MANIFEST').read_text(encoding='utf-8'))
spec = {
    'pairs': [
        {
            'name': p['name'],
            'candidate': str(Path('$OUT_ROOT') / p['candidate'] / 'per_sample.jsonl'),
            'baseline': str(Path('$OUT_ROOT') / p['baseline'] / 'per_sample.jsonl'),
        }
        for p in m['confirmatory_pairs']
    ]
}
Path('$OUT_ROOT/confirmatory_pair_spec.json').write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
"

"$PY" -m eval.compare_runs \
  --pair-spec "$OUT_ROOT/confirmatory_pair_spec.json" \
  --output "$OUT_ROOT/confirmatory_comparisons.json" \
  --alpha 0.05 \
  --resamples 10000 \
  --seed 20261224

echo "=== STEP 4: SUMMARIZE TABLE 1 & TABLE 2 ==="
"$PY" -m eval.summarize_step4_tables \
  --manifest "$MANIFEST" \
  --results-root "$OUT_ROOT" \
  --confirmatory "$OUT_ROOT/confirmatory_comparisons.json" \
  --output-json "$OUT_ROOT/table1_table2_summary.json" \
  --output-md "$OUT_ROOT/table1_table2.md"

echo "=== STEP 4: LOCKED TEST DONE: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
