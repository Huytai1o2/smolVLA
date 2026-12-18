#!/usr/bin/env bash
set -euo pipefail
module_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$module_dir/.."
exec "$module_dir/.venv-train/bin/python" -B -u \
  "$module_dir/reports/accuracy70/hybrid-image-tuning-v1/tune.py" "$@"
