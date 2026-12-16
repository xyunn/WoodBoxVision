#!/usr/bin/env bash
# Run from any directory. Never changes the system Python.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-view}"
case "$mode" in
  view) req=requirements-view.txt ;;
  gpu) req=requirements.txt ;;
  test) req=requirements-test.txt ;;
  *) echo '用法  bash setup.sh [view|gpu|test]' >&2; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]]; then
  "${PYTHON:-python3.10}" -m venv .venv
fi
P=.venv/bin/python
"$P" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else "请用 Python 3.10 创建 .venv")'
# The private repository omits the large Linux wheels. The offline bundle includes them.
source_args=(--timeout 90 --retries 3)
if [[ -d wheelhouse ]]; then
  source_args=(--no-index --find-links "$PWD/wheelhouse")
fi
"$P" -m pip install --disable-pip-version-check "${source_args[@]}" --only-binary=:all: --require-hashes -r requirements-view.lock
if [[ "$mode" != view ]]; then
  "$P" -m pip install --disable-pip-version-check --timeout 90 --retries 3 -r "$req"
fi
"$P" -m pip check
if [[ "$mode" = gpu ]]; then
  "$P" -B tools/check.py --gpu
else
  "$P" -B tools/check.py
fi
