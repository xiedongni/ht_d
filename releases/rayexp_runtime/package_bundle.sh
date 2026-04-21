#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST_DIR="${RELEASE_ROOT}/dist"
IMAGE_DIR="${RELEASE_ROOT}/image"
IMAGE_NAME="${RAYEXP_RUNTIME_IMAGE_NAME:-rayexp-runtime:release}"
IMAGE_ARCHIVE="${IMAGE_DIR}/rayexp-runtime-image.tar.gz"
BUNDLE_ROOT="${DIST_DIR}/rayexp-runtime-bundle"
BUNDLE_ARCHIVE="${DIST_DIR}/rayexp-runtime-bundle.tar.gz"

mkdir -p "${DIST_DIR}" "${IMAGE_DIR}"

rm -f "${IMAGE_ARCHIVE}"

"${RELEASE_ROOT}/build_release_tree.sh"

if docker info >/dev/null 2>&1; then
  if ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
    "${RELEASE_ROOT}/build_image.sh"
  fi
  docker save "${IMAGE_NAME}" | gzip -c > "${IMAGE_ARCHIVE}"
  echo "packaged prebuilt image ${IMAGE_NAME}"
else
  echo "docker daemon unavailable locally, skip exporting image archive"
fi

rm -rf "${BUNDLE_ROOT}"
mkdir -p "${BUNDLE_ROOT}"
cp -a "${RELEASE_ROOT}/remote" "${BUNDLE_ROOT}/remote"
cp -a "${RELEASE_ROOT}/README.md" "${BUNDLE_ROOT}/README.md"
cp -a "${RELEASE_ROOT}/Dockerfile" "${BUNDLE_ROOT}/Dockerfile"
cp -a "${RELEASE_ROOT}/.dockerignore" "${BUNDLE_ROOT}/.dockerignore"
cp -a "${RELEASE_ROOT}/app" "${BUNDLE_ROOT}/app"

if [[ -f "${IMAGE_ARCHIVE}" ]]; then
  mkdir -p "${BUNDLE_ROOT}/image"
  cp -a "${IMAGE_ARCHIVE}" "${BUNDLE_ROOT}/image/rayexp-runtime-image.tar.gz"
fi

tar -czf "${BUNDLE_ARCHIVE}" -C "${DIST_DIR}" rayexp-runtime-bundle
echo "bundle created at ${BUNDLE_ARCHIVE}"
