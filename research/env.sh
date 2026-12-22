#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=".:..${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$(cd ../.. && pwd)"
py=python3
if [ -n "${UMI_PYTHON:-}" ]; then py="$UMI_PYTHON"
elif [ -x .venv/bin/python ]; then py=.venv/bin/python
elif [ -x "$root/.rl/bin/python" ]; then py="$root/.rl/bin/python"; fi
if [ "$(uname)" = Linux ]; then
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
  system="${UMI_SYSTEM_ROOT:-$root/.system}"
  sys="$system/usr/lib/x86_64-linux-gnu"
  nv="$system/nvidia/usr"
  if [ -d "$sys" ]; then export LD_LIBRARY_PATH="$sys${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
  if [ "$MUJOCO_GL" = egl ] && [ -f "$nv/share/glvnd/egl_vendor.d/10_nvidia.json" ]; then
    export LD_LIBRARY_PATH="$nv/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$nv/share/glvnd/egl_vendor.d/10_nvidia.json"
  fi
  case "$MUJOCO_GL" in
    egl|osmesa) export PYOPENGL_PLATFORM="$MUJOCO_GL";;
  esac
fi
exec "$py" "$@"
