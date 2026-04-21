#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if ! command -v docker >/dev/null 2>&1; then
  echo "[deploy] docker command not found on this host" >&2
  exit 127
fi

IMAGE_NAME="${IMAGE_NAME:-rayrl-file-server:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-rayrl-file-server}"
BASE_IMAGE="${BASE_IMAGE:-python:3.11-slim}"
HOST_PORT="${HOST_PORT:-8088}"
CONTAINER_PORT="${CONTAINER_PORT:-8080}"
FILE_SERVER_ROOT="${FILE_SERVER_ROOT:-/data/files}"
AUTO_MOUNT_NFS="${AUTO_MOUNT_NFS:-true}"
CONTAINER_AUTO_MOUNT_NFS="${CONTAINER_AUTO_MOUNT_NFS:-false}"
NFS_SERVER="${NFS_SERVER:-192.168.99.242}"
NFS_EXPORT_PATH="${NFS_EXPORT_PATH:-/HT}"
NFS_MOUNT_POINT="${NFS_MOUNT_POINT:-/data/files}"
NFS_PORT="${NFS_PORT-}"
NFS_FS_TYPE="${NFS_FS_TYPE:-nfs}"
NFS_OPTIONS="${NFS_OPTIONS:-rw}"
PRIVILEGED_MODE="${PRIVILEGED_MODE:-false}"
DOCKER_EXTRA_ARGS="${DOCKER_EXTRA_ARGS:-}"
HEALTH_PATH="${HEALTH_PATH:-/health}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-30}"
HTTP_MOUNT_RETRIES="${HTTP_MOUNT_RETRIES:-5}"
HTTP_MOUNT_RETRY_DELAY="${HTTP_MOUNT_RETRY_DELAY:-2}"

echo "[deploy] building image ${IMAGE_NAME}"
docker build \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  -f "${PROJECT_ROOT}/dockers/file_server/Dockerfile" \
  -t "${IMAGE_NAME}" \
  "${PROJECT_ROOT}"

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "[deploy] removing existing container ${CONTAINER_NAME}"
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

RUN_ARGS=(
  run -d
  --name "${CONTAINER_NAME}"
  --restart unless-stopped
  -p "${HOST_PORT}:${CONTAINER_PORT}"
  -e "AUTO_MOUNT_NFS=${CONTAINER_AUTO_MOUNT_NFS}"
  -e "NFS_SERVER=${NFS_SERVER}"
  -e "NFS_EXPORT_PATH=${NFS_EXPORT_PATH}"
  -e "NFS_MOUNT_POINT=${NFS_MOUNT_POINT}"
  -e "NFS_PORT=${NFS_PORT}"
  -e "NFS_FS_TYPE=${NFS_FS_TYPE}"
  -e "NFS_OPTIONS=${NFS_OPTIONS}"
  -e "FILE_SERVER_ROOT=${FILE_SERVER_ROOT}"
  -e "FILE_SERVER_PORT=${CONTAINER_PORT}"
)

if [[ "${PRIVILEGED_MODE,,}" == "true" ]]; then
  RUN_ARGS+=(--privileged)
else
  RUN_ARGS+=(
    --cap-add SYS_ADMIN
    --security-opt apparmor=unconfined
    --security-opt seccomp=unconfined
  )
fi

if [[ -n "${DOCKER_EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=( ${DOCKER_EXTRA_ARGS} )
  RUN_ARGS+=("${EXTRA_ARGS[@]}")
fi

RUN_ARGS+=("${IMAGE_NAME}")

echo "[deploy] starting container ${CONTAINER_NAME}"
docker "${RUN_ARGS[@]}" >/dev/null

HEALTH_URL="http://127.0.0.1:${HOST_PORT}${HEALTH_PATH}"
MOUNT_URL="http://127.0.0.1:${HOST_PORT}/files/mount-nfs"

mount_via_http() {
  local payload
  local body_file
  body_file="$(mktemp)"
  trap 'rm -f "${body_file}"' RETURN
  payload="$(
  NFS_SERVER="${NFS_SERVER}" \
  NFS_EXPORT_PATH="${NFS_EXPORT_PATH}" \
  NFS_MOUNT_POINT="${NFS_MOUNT_POINT}" \
  NFS_FS_TYPE="${NFS_FS_TYPE}" \
  NFS_OPTIONS="${NFS_OPTIONS}" \
  NFS_PORT="${NFS_PORT}" \
  python3 - <<'PY'
import json
import os

data = {
    "server": os.environ["NFS_SERVER"],
    "export_path": os.environ["NFS_EXPORT_PATH"],
    "mount_point": os.environ["NFS_MOUNT_POINT"],
    "fs_type": os.environ["NFS_FS_TYPE"],
    "options": os.environ["NFS_OPTIONS"],
}
port = os.environ.get("NFS_PORT", "").strip()
if port:
    data["port"] = int(port)
print(json.dumps(data))
PY
)"

  echo "[deploy] mounting NFS via HTTP: ${NFS_SERVER}:${NFS_EXPORT_PATH} -> ${NFS_MOUNT_POINT}"
  local attempt http_code
  for attempt in $(seq 1 "${HTTP_MOUNT_RETRIES}"); do
    http_code="$(curl -sS -o "${body_file}" -w '%{http_code}' -X POST "${MOUNT_URL}" -H 'Content-Type: application/json' -d "${payload}" || true)"
    if [[ "${http_code}" =~ ^2 ]]; then
      echo "[deploy] mount response: $(cat "${body_file}")"
      return 0
    fi

    echo "[deploy] HTTP mount attempt ${attempt}/${HTTP_MOUNT_RETRIES} failed with status ${http_code}" >&2
    if [[ -s "${body_file}" ]]; then
      echo "[deploy] mount error body: $(cat "${body_file}")" >&2
    fi
    if (( attempt < HTTP_MOUNT_RETRIES )); then
      sleep "${HTTP_MOUNT_RETRY_DELAY}"
    fi
  done

  echo "[deploy] HTTP mount request failed after ${HTTP_MOUNT_RETRIES} attempts" >&2
  docker logs "${CONTAINER_NAME}" || true
  exit 1
}

echo "[deploy] waiting for health: ${HEALTH_URL}"
if command -v curl >/dev/null 2>&1; then
  deadline=$((SECONDS + STARTUP_TIMEOUT))
  while (( SECONDS < deadline )); do
    if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
      echo "[deploy] container exited before becoming healthy" >&2
      docker logs "${CONTAINER_NAME}" || true
      exit 1
    fi

    if curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; then
      if [[ "${AUTO_MOUNT_NFS,,}" == "true" ]]; then
        mount_via_http
      fi
      echo "[deploy] file server is ready"
      echo "[deploy] docs url:   http://127.0.0.1:${HOST_PORT}/docs"
      echo "[deploy] health url: ${HEALTH_URL}"
      echo "[deploy] root info:  http://127.0.0.1:${HOST_PORT}/files/root"
      echo "[deploy] logs:       docker logs -f ${CONTAINER_NAME}"
      exit 0
    fi

    sleep 1
  done

  echo "[deploy] health check timed out after ${STARTUP_TIMEOUT}s" >&2
  docker logs "${CONTAINER_NAME}" || true
  exit 1
fi

echo "[deploy] curl not found on host, skipped readiness probe"
echo "[deploy] docs url:   http://127.0.0.1:${HOST_PORT}/docs"
echo "[deploy] health url: ${HEALTH_URL}"
echo "[deploy] root info:  http://127.0.0.1:${HOST_PORT}/files/root"
echo "[deploy] logs:       docker logs -f ${CONTAINER_NAME}"
