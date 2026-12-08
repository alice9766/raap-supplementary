#!/usr/bin/env bash
set -euo pipefail
TASK_PACKAGE_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
export RAAP_ENGINE_ROOT="$TASK_PACKAGE_DIR/engine/work"
python "$TASK_PACKAGE_DIR/code/verify_kappa_outputs_independent.py" --results "$TASK_PACKAGE_DIR/results" --output-dir "$TASK_PACKAGE_DIR/recheck_results"
