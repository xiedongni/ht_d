#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/env"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

RAYEXP_CONTAINER_NAME="${RAYEXP_CONTAINER_NAME:-rayexp-service}"

docker rm -f "${RAYEXP_CONTAINER_NAME}" >/dev/null 2>&1 || true
echo "removed container ${RAYEXP_CONTAINER_NAME}"
