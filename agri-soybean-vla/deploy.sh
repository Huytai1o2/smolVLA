#!/usr/bin/env bash
set -euo pipefail

MODULE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$MODULE_DIR/.venv-train/bin/python"
PORT="${AGRI_PORT:-8001}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Thiếu môi trường train: $PYTHON" >&2
  exit 1
fi
cd "$MODULE_DIR/.."
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec "$PYTHON" -B -u -m agri_vla.hybrid_deploy --port "$PORT"
