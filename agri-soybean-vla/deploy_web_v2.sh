#!/usr/bin/env bash
set -euo pipefail

MODULE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$MODULE_DIR/.venv-train/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "Thiếu môi trường train: $PYTHON" >&2
  exit 1
fi

cd "$MODULE_DIR/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export AGRI_MQTT_ENABLED="${AGRI_MQTT_ENABLED:-1}"
exec "$PYTHON" -B -u -m agri_vla.hybrid_live --model smolvla-9000 \
  --device "${AGRI_DEVICE:-cuda}" --port "${AGRI_PORT:-8002}" "$@"
