#!/usr/bin/env bash
set -euo pipefail

MODULE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export AGRI_PORT="${AGRI_PORT:-8000}"
export AGRI_MQTT_ENABLED="${AGRI_MQTT_ENABLED:-1}"
exec bash "$MODULE_DIR/deploy.sh"
