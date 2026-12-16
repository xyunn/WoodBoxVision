#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/experiments/size_geometry_37:$PWD/woodbox_ui:$PWD/scripts"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${WB_PYTHON:-$PWD/.venv/bin/python}" -B -m pytest -q -rs --tb=short -p no:cacheprovider woodbox_ui experiments/size_geometry_37 "$@"
