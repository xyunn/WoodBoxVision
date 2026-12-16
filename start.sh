#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONNOUSERSITE=1 YOLO_AUTOINSTALL=false
unset PYTHONPATH
P="${WB_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$P" ]]; then
  echo "请先运行 bash setup.sh view 或 bash setup.sh gpu" >&2
  exit 1
fi
exec "$P" -B tools/serve.py "$@"
