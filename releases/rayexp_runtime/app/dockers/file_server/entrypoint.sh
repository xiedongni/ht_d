#!/usr/bin/env bash
set -euo pipefail

AUTO_MOUNT_NFS="${AUTO_MOUNT_NFS:-false}"
NFS_SERVER="${NFS_SERVER:-}"
NFS_EXPORT_PATH="${NFS_EXPORT_PATH:-}"
NFS_MOUNT_POINT="${NFS_MOUNT_POINT:-/data/files}"
NFS_FS_TYPE="${NFS_FS_TYPE:-nfs}"
NFS_OPTIONS="${NFS_OPTIONS:-rw}"
NFS_PORT="${NFS_PORT:-}"
FILE_SERVER_ROOT="${FILE_SERVER_ROOT:-$NFS_MOUNT_POINT}"
FILE_SERVER_HOST="${FILE_SERVER_HOST:-0.0.0.0}"
FILE_SERVER_PORT="${FILE_SERVER_PORT:-8080}"

mkdir -p "${FILE_SERVER_ROOT}"
mkdir -p "${NFS_MOUNT_POINT}"

if [[ "${AUTO_MOUNT_NFS,,}" == "true" ]]; then
  if [[ -z "${NFS_SERVER}" || -z "${NFS_EXPORT_PATH}" ]]; then
    echo "[entrypoint] AUTO_MOUNT_NFS=true but NFS_SERVER/NFS_EXPORT_PATH is missing" >&2
    exit 1
  fi

  if grep -qs " ${NFS_MOUNT_POINT} " /proc/self/mounts; then
    echo "[entrypoint] mount point already mounted: ${NFS_MOUNT_POINT}"
  else
    mount_opts="${NFS_OPTIONS}"
    if [[ -n "${NFS_PORT}" ]]; then
      if [[ -n "${mount_opts}" ]]; then
        mount_opts="${mount_opts},"
      fi
      mount_opts="${mount_opts}port=${NFS_PORT},mountport=${NFS_PORT}"
    fi
    echo "[entrypoint] mounting ${NFS_SERVER}:${NFS_EXPORT_PATH} -> ${NFS_MOUNT_POINT}"
    mount -t "${NFS_FS_TYPE}" -o "${mount_opts}" "${NFS_SERVER}:${NFS_EXPORT_PATH}" "${NFS_MOUNT_POINT}"
  fi
fi

echo "[entrypoint] file root: ${FILE_SERVER_ROOT}"
exec uvicorn app:app --host "${FILE_SERVER_HOST}" --port "${FILE_SERVER_PORT}"
