#!/usr/bin/env bash
# Build an isolated copy. Reusing an earlier run is never implicit.
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -ne 2 ]; then
  echo 'Usage: ./reproduce.sh {weights|demos|fresh|prepare} /absolute/path/to/new-run' >&2; exit 2
fi
mode="$1"
target="$2"
case "$mode" in weights|demos|fresh|prepare) ;; *) echo 'Invalid mode' >&2; exit 2;; esac
case "$target" in /*) ;; *) echo 'Pass an absolute path.' >&2; exit 2;; esac
if [ -e "$target" ] || [ -L "$target" ]; then echo 'Choose a new output directory.' >&2; exit 2; fi
mkdir -p "$target/UMI_VT01/research"
dest="$target/UMI_VT01/research"
cp -R ../sim "$dest/../"
cp ../demo.py ../tactile_rgb.py "$dest/../"
cp ./*.py ./*.sh ./*.md ./*.cjs ./*.css ./*.in requirements.txt "$dest/"
mkdir -p "$dest/logs" "$dest/data" "$dest/plan" "$dest/results"
if [ "$mode" != fresh ]; then
  cp data/demos.h5 data/*.json "$dest/data/"
  cp plan/protocol.json plan/window.sha256 "$dest/plan/"
fi
if [ "$mode" = weights ] || [ "$mode" = prepare ]; then
  for a in A B C; do
    for s in 17 41 83 109 137; do
      mkdir -p "$dest/weights/$a$s"
      cp "weights/$a$s/step4000.pt" "weights/$a$s/loss.jsonl" "$dest/weights/$a$s/"
    done
  done
fi
export UMI_PYTHON="$(./env.sh -c 'import sys; print(sys.executable)')"
if [ "$(uname)" = Linux ]; then
  export UMI_SYSTEM_ROOT="${UMI_SYSTEM_ROOT:-$(cd ../.. && pwd)/.system}"
fi
cd "$dest"
if [ "$mode" = prepare ]; then ./env.sh audit.py; echo "Prepared $dest"; exit; fi
if [ "$mode" = fresh ]; then
  ./env.sh -u expert.py | tee logs/pilot.txt
  ./env.sh -u collect.py | tee logs/collection.txt
fi
if [ "$mode" != weights ]; then
  ./env.sh -u train.py --seeds 17 --arms C A B | tee logs/train17.txt
  ./env.sh -u train.py --seeds 41 83 109 137 | tee logs/other_seeds.txt
fi
if [ "$mode" = fresh ]; then
  ./env.sh freeze_plan.py
  sha256sum window_protocol.md window.py > plan/window.sha256
fi
./run_evaluation.sh | tee logs/evaluation.txt
./env.sh -u counterfactual.py --workers "${WORKERS:-6}" | tee logs/open.txt
./gather.sh val main freeze open early late mild hard
./run_window.sh | tee logs/window.txt
./env.sh frames.py pack
sha256sum frames/frames_*.h5 > frames/sha256.txt
./env.sh validation_images.py --pack
./env.sh signals.py
./env.sh analysis.py
./env.sh analysis_window.py
./env.sh supplement.py
./env.sh check_inference.py trials/main test_19_00_0 test_19_00_1 test_18_00_1 --out results/cpu_check.json
./env.sh excerpts.py
./env.sh replay_video.py
./env.sh demonstration_video.py
./env.sh explore.py
echo "Finished. New measurements: $dest/results. Review before using a narrative written for another run."
