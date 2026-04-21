#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_SH_DEFAULT="/opt/conda/etc/profile.d/conda.sh"

APP_MODULE="${HTTP_SERVICE_APP:-src.http_service:app}"
HOST="${HTTP_SERVICE_HOST:-0.0.0.0}"
PORT="${HTTP_SERVICE_PORT:-18083}"
ENV_NAME="${HTTP_SERVICE_CONDA_ENV:-marl_ray_310}"
RAY_CONFIG_FILE="${HTTP_SERVICE_RAY_CONFIG_FILE:-${ROOT_DIR}/configs/ray/default.yaml}"
LOG_DIR="${HTTP_SERVICE_LOG_DIR:-${ROOT_DIR}/logs/http_service}"
PID_FILE="${HTTP_SERVICE_PID_FILE:-${LOG_DIR}/http_service.pid}"
LOG_FILE="${HTTP_SERVICE_LOG_FILE:-${LOG_DIR}/http_service.log}"
HEALTH_URL="${HTTP_SERVICE_HEALTH_URL:-http://127.0.0.1:${PORT}/health}"
RESET_MANAGER_PATH="${HTTP_SERVICE_RESET_MANAGER_PATH:-/admin/reset-job-manager}"
CONDA_SH="${HTTP_SERVICE_CONDA_SH:-$CONDA_SH_DEFAULT}"
NO_PROXY_VALUE="${HTTP_SERVICE_NO_PROXY:-127.0.0.1,localhost,192.168.99.242}"
RESET_MANAGER_ON_START_DEFAULT="${RAYRL_RESET_MANAGER_ON_START:-0}"
RESET_MANAGER_RAY_ADDRESS_DEFAULT="${RAYRL_RESET_MANAGER_RAY_ADDRESS:-}"
WARMUP_ON_START_DEFAULT="${RAYRL_WARMUP_ON_START:-1}"
WARMUP_RAY_ADDRESS_DEFAULT="${RAYRL_WARMUP_RAY_ADDRESS:-}"

mkdir -p "${LOG_DIR}"

usage() {
  cat <<EOF
Usage:
  $(basename "$0") [--port <port>] start [--reset-manager] [--ray-address <ray://host:10001>] [--no-warmup] [--warmup-ray-address <ray://host:10001>]
  $(basename "$0") stop
  $(basename "$0") [--port <port>] restart [--reset-manager] [--ray-address <ray://host:10001>] [--no-warmup] [--warmup-ray-address <ray://host:10001>]
  $(basename "$0") status
  $(basename "$0") health
  $(basename "$0") logs [N]
  $(basename "$0") logs-follow
  $(basename "$0") reset-manager [ray://host:10001]

Environment overrides:
  HTTP_SERVICE_CONDA_ENV
  HTTP_SERVICE_HOST
  HTTP_SERVICE_PORT
  HTTP_SERVICE_APP
  HTTP_SERVICE_LOG_DIR
  HTTP_SERVICE_PID_FILE
  HTTP_SERVICE_LOG_FILE
  HTTP_SERVICE_CONDA_SH
  HTTP_SERVICE_NO_PROXY
  RAYRL_RESET_MANAGER_ON_START
  RAYRL_RESET_MANAGER_RAY_ADDRESS
  RAYRL_WARMUP_ON_START
  RAYRL_WARMUP_RAY_ADDRESS
EOF
}

require_command() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "missing command: ${cmd}" >&2
    exit 1
  fi
}

read_default_ray_address_from_config() {
  local config_path="${1:-}"
  [[ -n "${config_path}" ]] || return 0
  [[ -f "${config_path}" ]] || return 0

  awk '
    /^[[:space:]]*#/ { next }
    /^[^[:space:]]/ && $1 != "address:" { next }
    /^[[:space:]]*address:[[:space:]]*/ {
      value = $0
      sub(/^[[:space:]]*address:[[:space:]]*/, "", value)
      sub(/[[:space:]]+#.*$/, "", value)
      gsub(/^["'\'']|["'\'']$/, "", value)
      if (value == "" || value == "null" || value == "NULL" || value == "~") {
        exit 0
      }
      print value
      exit 0
    }
  ' "${config_path}"
}

resolve_default_ray_addresses() {
  local configured_ray_address=""
  configured_ray_address="$(read_default_ray_address_from_config "${RAY_CONFIG_FILE}")"

  if [[ -z "${RESET_MANAGER_RAY_ADDRESS_DEFAULT}" ]] && [[ -n "${configured_ray_address}" ]]; then
    RESET_MANAGER_RAY_ADDRESS_DEFAULT="${configured_ray_address}"
  fi
  if [[ -z "${WARMUP_RAY_ADDRESS_DEFAULT}" ]] && [[ -n "${configured_ray_address}" ]]; then
    WARMUP_RAY_ADDRESS_DEFAULT="${configured_ray_address}"
  fi
}

resolve_default_ray_addresses

detach_command() {
  if command -v setsid >/dev/null 2>&1; then
    setsid "$@"
    return
  fi
  "$@"
}

read_pid() {
  if [[ -f "${PID_FILE}" ]]; then
    tr -d '[:space:]' < "${PID_FILE}"
  fi
}

is_pid_running() {
  local pid="${1:-}"
  local stat
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" >/dev/null 2>&1 || return 1
  stat="$(ps -o stat= -p "${pid}" 2>/dev/null | awk 'NR==1{print $1}')"
  [[ -n "${stat}" ]] || return 1
  [[ "${stat}" != Z* ]]
}

find_service_pid() {
  pgrep -f "uvicorn.*${APP_MODULE}.*--host ${HOST}.*--port ${PORT}" | head -n 1 || true
}

find_service_pids() {
  pgrep -f "uvicorn.*${APP_MODULE}.*--host ${HOST}.*--port ${PORT}" || true
}

read_pgid() {
  local pid="${1:-}"
  [[ -n "${pid}" ]] || return 1
  ps -o pgid= -p "${pid}" 2>/dev/null | awk 'NR==1{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $0); print $0}'
}

ensure_pid_file_consistent() {
  local pid
  pid="$(read_pid || true)"
  if [[ -n "${pid}" ]] && ! is_pid_running "${pid}"; then
    rm -f "${PID_FILE}"
  fi
}

service_status_text() {
  ensure_pid_file_consistent
  local pid
  pid="$(read_pid || true)"
  if [[ -z "${pid}" ]]; then
    pid="$(find_service_pid)"
  fi

  if [[ -n "${pid}" ]] && is_pid_running "${pid}"; then
    echo "running"
  else
    echo "stopped"
  fi
}

print_status() {
  ensure_pid_file_consistent
  local pid
  local status
  status="$(service_status_text)"
  pid="$(read_pid || true)"
  if [[ -z "${pid}" ]]; then
    pid="$(find_service_pid)"
  fi

  echo "status: ${status}"
  echo "app: ${APP_MODULE}"
  echo "host: ${HOST}"
  echo "port: ${PORT}"
  echo "conda_env: ${ENV_NAME}"
  echo "pid: ${pid:-none}"
  echo "pid_file: ${PID_FILE}"
  echo "log_file: ${LOG_FILE}"
}

wait_for_service_ready() {
  require_command curl

  local deadline
  deadline=$((SECONDS + 60))
  local response

  while (( SECONDS < deadline )); do
    response="$(NO_PROXY="${NO_PROXY_VALUE}" no_proxy="${NO_PROXY_VALUE}" curl --noproxy '*' -sS --max-time 5 "${HEALTH_URL}" || true)"
    if [[ -n "${response}" ]] && python - <<'PY' "${response}"
import json
import sys

raw = sys.argv[1]
try:
    payload = json.loads(raw)
except Exception:
    raise SystemExit(1)

data = payload.get("data", {}) if isinstance(payload, dict) else {}
ready = bool(data.get("ready", False))
status = str(data.get("status", "")).strip().lower()
raise SystemExit(0 if ready and status == "up" else 1)
PY
    then
      return 0
    fi
    sleep 1
  done

  echo "service did not become ready within 60s; check log: ${LOG_FILE}" >&2
  return 1
}

start_service() {
  require_command curl

  local reset_manager_on_start="${RESET_MANAGER_ON_START_DEFAULT}"
  local reset_manager_ray_address="${RESET_MANAGER_RAY_ADDRESS_DEFAULT}"
  local warmup_on_start="${WARMUP_ON_START_DEFAULT}"
  local warmup_ray_address="${WARMUP_RAY_ADDRESS_DEFAULT}"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --reset-manager)
        reset_manager_on_start="1"
        shift
        ;;
      --ray-address)
        [[ $# -ge 2 ]] || { echo "missing value for --ray-address" >&2; exit 1; }
        reset_manager_ray_address="$2"
        if [[ -z "${warmup_ray_address}" ]]; then
          warmup_ray_address="$2"
        fi
        shift 2
        ;;
      --no-warmup)
        warmup_on_start="0"
        shift
        ;;
      --warmup-ray-address)
        [[ $# -ge 2 ]] || { echo "missing value for --warmup-ray-address" >&2; exit 1; }
        warmup_ray_address="$2"
        shift 2
        ;;
      *)
        echo "unknown start option: $1" >&2
        usage
        exit 1
        ;;
    esac
  done

  ensure_pid_file_consistent
  local status
  status="$(service_status_text)"
  if [[ "${status}" == "running" ]]; then
    echo "service already running"
    print_status
    return 0
  fi

  : > "${LOG_FILE}"

  detach_command nohup bash -lc "
    set -euo pipefail
    source '${CONDA_SH}'
    conda activate '${ENV_NAME}'
    export NO_PROXY='${NO_PROXY_VALUE}'
    export no_proxy='${NO_PROXY_VALUE}'
    export RAYRL_RESET_MANAGER_ON_START='${reset_manager_on_start}'
    export RAYRL_RESET_MANAGER_RAY_ADDRESS='${reset_manager_ray_address}'
    export RAYRL_WARMUP_ON_START='${warmup_on_start}'
    export RAYRL_WARMUP_RAY_ADDRESS='${warmup_ray_address}'
    cd '${ROOT_DIR}'
    exec python -m uvicorn '${APP_MODULE}' --host '${HOST}' --port '${PORT}'
  " >> "${LOG_FILE}" 2>&1 &

  local pid="$!"
  local service_pid=""
  echo "${pid}" > "${PID_FILE}"

  sleep 2

  service_pid="$(find_service_pid)"
  if [[ -n "${service_pid}" ]] && is_pid_running "${service_pid}"; then
    pid="${service_pid}"
    echo "${pid}" > "${PID_FILE}"
  elif ! is_pid_running "${pid}"; then
    echo "failed to start service; check log: ${LOG_FILE}" >&2
    rm -f "${PID_FILE}"
    exit 1
  fi

  if ! wait_for_service_ready; then
    exit 1
  fi

  echo "service started"
  print_status
}

stop_service() {
  ensure_pid_file_consistent
  local pid
  local matched_pids
  local candidates=()
  local seen=" "
  local candidate
  local pgid
  local -a pgids=()
  local i

  pid="$(read_pid || true)"
  if [[ -n "${pid}" ]] && is_pid_running "${pid}"; then
    candidates+=("${pid}")
  fi

  matched_pids="$(find_service_pids)"
  if [[ -n "${matched_pids}" ]]; then
    while IFS= read -r candidate; do
      [[ -n "${candidate}" ]] || continue
      candidates+=("${candidate}")
    done <<< "${matched_pids}"
  fi

  if [[ ${#candidates[@]} -eq 0 ]]; then
    echo "service already stopped"
    rm -f "${PID_FILE}"
    return 0
  fi

  for candidate in "${candidates[@]}"; do
    [[ -n "${candidate}" ]] || continue
    if [[ "${seen}" == *" ${candidate} "* ]]; then
      continue
    fi
    seen="${seen}${candidate} "

    pgid="$(read_pgid "${candidate}" || true)"
    if [[ -n "${pgid}" ]] && [[ "${pgid}" =~ ^[0-9]+$ ]] && [[ "${pgid}" -gt 1 ]]; then
      pgids+=("${pgid}")
      kill -"${pgid}" >/dev/null 2>&1 || true
    fi
    kill "${candidate}" >/dev/null 2>&1 || true
  done

  for i in $(seq 1 15); do
    local still_running=0
    for candidate in "${candidates[@]}"; do
      if is_pid_running "${candidate}"; then
        still_running=1
        break
      fi
    done
    if [[ "${still_running}" -eq 0 ]]; then
      rm -f "${PID_FILE}"
      echo "service stopped"
      return 0
    fi
    sleep 1
  done

  seen=" "
  for pgid in "${pgids[@]}"; do
    [[ -n "${pgid}" ]] || continue
    if [[ "${seen}" == *" ${pgid} "* ]]; then
      continue
    fi
    seen="${seen}${pgid} "
    kill -9 -"${pgid}" >/dev/null 2>&1 || true
  done

  seen=" "
  for candidate in "${candidates[@]}"; do
    [[ -n "${candidate}" ]] || continue
    if [[ "${seen}" == *" ${candidate} "* ]]; then
      continue
    fi
    seen="${seen}${candidate} "
    kill -9 "${candidate}" >/dev/null 2>&1 || true
  done

  sleep 1
  ensure_pid_file_consistent
  if [[ "$(service_status_text)" == "stopped" ]]; then
    rm -f "${PID_FILE}"
    echo "service force-stopped"
    return 0
  fi

  echo "failed to stop service completely; check remaining processes with: ps -ef | grep uvicorn" >&2
  return 1
}

health_check() {
  require_command curl
  NO_PROXY="${NO_PROXY_VALUE}" no_proxy="${NO_PROXY_VALUE}" curl --noproxy '*' -sS --max-time 5 "${HEALTH_URL}"
}

show_logs() {
  local lines="${1:-200}"
  tail -n "${lines}" "${LOG_FILE}"
}

follow_logs() {
  touch "${LOG_FILE}"
  tail -f "${LOG_FILE}"
}

reset_manager() {
  require_command curl
  local ray_address="${1:-${RESET_MANAGER_RAY_ADDRESS_DEFAULT}}"
  local payload='{}'
  if [[ -n "${ray_address}" ]]; then
    payload="{\"ray_address\":\"${ray_address}\"}"
  fi
  NO_PROXY="${NO_PROXY_VALUE}" no_proxy="${NO_PROXY_VALUE}" curl --noproxy '*' -sS -X POST "http://127.0.0.1:${PORT}${RESET_MANAGER_PATH}" \
    -H 'Content-Type: application/json' \
    -d "${payload}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      [[ $# -ge 2 ]] || { echo "missing value for --port" >&2; exit 1; }
      PORT="$2"
      HEALTH_URL="${HTTP_SERVICE_HEALTH_URL:-http://127.0.0.1:${PORT}/health}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      break
      ;;
  esac
done

command_name="${1:-}"
if [[ -z "${command_name}" ]]; then
  usage
  exit 1
fi
shift || true

case "${command_name}" in
  start)
    start_service "$@"
    ;;
  stop)
    stop_service
    ;;
  restart)
    stop_service
    start_service "$@"
    ;;
  status)
    print_status
    ;;
  health)
    health_check
    ;;
  logs)
    show_logs "${1:-200}"
    ;;
  logs-follow)
    follow_logs
    ;;
  reset-manager)
    reset_manager "${1:-}"
    ;;
  *)
    echo "unknown command: ${command_name}" >&2
    usage
    exit 1
    ;;
esac
