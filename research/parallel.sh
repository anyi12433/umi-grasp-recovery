#!/usr/bin/env bash
# Split one randomized list of jobs over N independent headless processes.
set -eu
cd "$(dirname "$0")"
n="$1"
label="$2"
shift 2
mkdir -p logs
jobs=()
for ((i=0;i<n;i++)); do
  ./env.sh -u rollout.py --shards "$n" --shard "$i" "$@" > "logs/${label}_${i}.txt" 2>&1 &
  jobs+=("$!")
done
status=0
for pid in "${jobs[@]}"; do
  wait "$pid" || status=1
done
for ((i=0;i<n;i++)); do tail -n 7 "logs/${label}_${i}.txt"; done
exit "$status"
