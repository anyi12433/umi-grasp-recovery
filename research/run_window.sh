#!/usr/bin/env bash
# Supplemental check. No writes to primary data or weights.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results
n="${WORKERS:-6}"
jobs=()
for ((i=0;i<n;i++)); do
  ./env.sh -u window.py --resume --shards "$n" --shard "$i" > "logs/window_${i}.txt" 2>&1 &
  jobs+=("$!")
done
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
if [ "$status" != 0 ]; then tail -n 8 logs/window_*.txt; exit 1; fi
./env.sh -u qa_window.py
find trials/window -name '*.npz' -print0 | LC_ALL=C sort -z | tar --null -T - -cf results/window_telemetry.tar
sha256sum results/window_telemetry.tar >> results/telemetry.sha256
echo 'WINDOW_COMPLETE'
