#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-rayrl-file-server}"

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  docker rm -f "${CONTAINER_NAME}"
  echo "[stop] removed container ${CONTAINER_NAME}"
else
  echo "[stop] container not found: ${CONTAINER_NAME}"
fi
