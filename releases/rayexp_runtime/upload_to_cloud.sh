#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST_ARCHIVE="${RELEASE_ROOT}/dist/rayexp-runtime-bundle.tar.gz"
REMOTE_USER="${RAYEXP_CLOUD_USER:-root}"
REMOTE_HOST="${RAYEXP_CLOUD_HOST:-8.162.25.39}"
DEFAULT_REMOTE_PASSWORD='#gui{2024}@210'
REMOTE_PASSWORD="${RAYEXP_CLOUD_PASSWORD:-$DEFAULT_REMOTE_PASSWORD}"
REMOTE_BASE_DIR="${RAYEXP_CLOUD_BASE_DIR:-/root/rayexp-runtime-bundle}"
RUN_INSTALL=0
RUN_SMOKE=0
RUN_FULL_TESTS=0
SSH_OPTS=(
  -o StrictHostKeyChecking=no
  -o PreferredAuthentications=password
  -o PubkeyAuthentication=no
)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install)
      RUN_INSTALL=1
      shift
      ;;
    --smoke)
      RUN_SMOKE=1
      shift
      ;;
    --full-tests)
      RUN_FULL_TESTS=1
      shift
      ;;
    *)
      echo "unknown option: $1" >&2
      exit 1
      ;;
  esac
done

# Always refresh the release bundle so cloud uploads reflect the current
# workspace instead of a stale cached dist archive from an earlier run.
"${RELEASE_ROOT}/package_bundle.sh"

if ! command -v sshpass >/dev/null 2>&1; then
  apt-get update
  apt-get install -y sshpass
fi

sshpass -p "${REMOTE_PASSWORD}" ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "rm -rf '${REMOTE_BASE_DIR}' && mkdir -p '${REMOTE_BASE_DIR}'"
sshpass -p "${REMOTE_PASSWORD}" scp "${SSH_OPTS[@]}" "${DIST_ARCHIVE}" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_BASE_DIR}/rayexp-runtime-bundle.tar.gz"
sshpass -p "${REMOTE_PASSWORD}" ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "cd '${REMOTE_BASE_DIR}' && tar -xzf rayexp-runtime-bundle.tar.gz"

if [[ "${RUN_INSTALL}" == "1" ]]; then
  sshpass -p "${REMOTE_PASSWORD}" ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "cd '${REMOTE_BASE_DIR}/rayexp-runtime-bundle' && ./remote/install.sh"
fi

if [[ "${RUN_SMOKE}" == "1" ]]; then
  sshpass -p "${REMOTE_PASSWORD}" ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "cd '${REMOTE_BASE_DIR}/rayexp-runtime-bundle' && ./remote/smoke_test.sh"
fi

if [[ "${RUN_FULL_TESTS}" == "1" ]]; then
  sshpass -p "${REMOTE_PASSWORD}" ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "cd '${REMOTE_BASE_DIR}/rayexp-runtime-bundle' && ./remote/run_full_tests.sh"
fi

echo "uploaded bundle to ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_BASE_DIR}"
