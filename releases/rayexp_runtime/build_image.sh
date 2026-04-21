#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="${RAYEXP_RUNTIME_IMAGE_NAME:-rayexp-runtime:release}"

"${RELEASE_ROOT}/build_release_tree.sh"

docker build -t "${IMAGE_NAME}" "${RELEASE_ROOT}"
echo "built image ${IMAGE_NAME}"
