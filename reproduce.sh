#!/usr/bin/env bash
# usage: ./reproduce.sh table | smoke | check TASK | check test | check ood | run TASK | train      (WORKERS=2 by default)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore MUJOCO_GL="${MUJOCO_GL:-osmesa}"
W="${WORKERS:-2}"
case "${1:-table}" in
  table) python src/verify.py ;;
  smoke) python src/smoke_test.py ;;
  check) python src/check.py "${2:?usage: ./reproduce.sh check TASK|test|ood}" "$W" ;;
  run)   python src/run_task.py "${2:?usage: ./reproduce.sh run TASK}" ;;
  train) python src/train.py ;;
  *) echo "usage: ./reproduce.sh table | smoke | check TASK|test|ood | run TASK | train"; exit 1 ;;
esac
