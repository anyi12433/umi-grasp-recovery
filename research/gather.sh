#!/usr/bin/env bash
# Collect compact metrics/telemetry without recompressing every camera frame.
set -eu
cd "$(dirname "$0")"
mkdir -p results
./env.sh -u qa_rollouts.py "$@" --images
for name in "$@"; do
  path="trials/$name"
  if [ "$name" = val ]; then path=val/main; fi
  find "$path" -name '*.npz' -print0 | LC_ALL=C sort -z | tar --null -T - -cf "results/${name}_telemetry.tar"
  sha256sum "results/${name}_telemetry.tar" >> results/telemetry.sha256
done
