#!/usr/bin/env bash
set -euo pipefail
raap_package_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RAAP_ENGINE_ROOT="${raap_package_root}/engine/work"
exec python "${raap_package_root}/code/run_kappa_extension.py" --output-dir "${raap_package_root}/rerun_results" "$@"
