#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/env"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

RAYEXP_CONTAINER_NAME="${RAYEXP_CONTAINER_NAME:-rayexp-service}"
RAYEXP_HOST_PORT="${RAYEXP_HOST_PORT:-18083}"

for _ in $(seq 1 30); do
  if curl --fail --silent --show-error "http://127.0.0.1:${RAYEXP_HOST_PORT}/health" >/tmp/rayexp-smoke-health.json; then
    cat /tmp/rayexp-smoke-health.json
    break
  fi
  sleep 1
done

if [[ ! -s /tmp/rayexp-smoke-health.json ]]; then
  echo "service health check did not succeed within timeout" >&2
  exit 1
fi

docker exec "${RAYEXP_CONTAINER_NAME}" python -m src.cli.app --project-dir examples/http_project_demo inspect --json >/tmp/rayexp-smoke-inspect.json
cat /tmp/rayexp-smoke-inspect.json
