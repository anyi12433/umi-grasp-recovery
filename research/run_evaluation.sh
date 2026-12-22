#!/usr/bin/env bash
# Run from this folder after all models have been trained.
set -euo pipefail
cd "$(dirname "$0")"
workers="${WORKERS:-6}"
mkdir -p logs
./env.sh -u audit.py | tee logs/check_data_weights.txt
./env.sh - <<'PY'
from pathlib import Path
import hashlib, json
from design import *
p=json.loads(Path('plan/protocol.json').read_text())
for path,digest in p['hashes'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
print('Executable inputs match the locked schedule.')
for arm in ARMS:
    for seed in SEEDS:
        path=Path('weights')/f'{arm}{seed}'/'step4000.pt'
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path)
PY
echo 'Validation'
./parallel.sh "$workers" finalval --split val --out val/main --images --resume
echo 'Primary'
./parallel.sh "$workers" main --split test --out trials/main --images --resume
echo 'Freeze C at pre-pulse tactile image'
./parallel.sh "$workers" freeze --split test --out trials/freeze --variant pulse --diagnostic freeze --arms C --resume
echo 'Timing and severity'
for variant in early late mild hard; do
  ./parallel.sh "$workers" "$variant" --split test --variant "$variant" --out "trials/$variant" --reps 1 --resume
done
echo 'POLICY_EVALUATION_COMPLETE'
