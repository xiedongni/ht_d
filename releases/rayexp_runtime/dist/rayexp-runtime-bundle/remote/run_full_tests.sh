#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${SCRIPT_DIR}/env"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

RAYEXP_BASE_DIR="${RAYEXP_BASE_DIR:-/opt/rayexp-runtime}"
RAYEXP_IMAGE_NAME="${RAYEXP_IMAGE_NAME:-rayexp-runtime:release}"
RAYEXP_KEEP_TEST_REPORTS="${RAYEXP_KEEP_TEST_REPORTS:-2}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
REPORT_DIR="${RAYEXP_BASE_DIR}/test-reports/${RUN_ID}"
APP_DIR="${BUNDLE_ROOT}/app"

cleanup_old_reports() {
  local reports_dir="${RAYEXP_BASE_DIR}/test-reports"
  [[ -d "${reports_dir}" ]] || return 0
  mapfile -t report_dirs < <(find "${reports_dir}" -mindepth 1 -maxdepth 1 -type d | sort)
  local keep_count="${RAYEXP_KEEP_TEST_REPORTS}"
  local total="${#report_dirs[@]}"
  local remove_count=$(( total - keep_count ))
  if (( remove_count <= 0 )); then
    return 0
  fi
  local idx
  for (( idx=0; idx<remove_count; idx++ )); do
    rm -rf "${report_dirs[idx]}"
  done
}

cleanup_old_reports

mkdir -p \
  "${REPORT_DIR}/root/artifacts" \
  "${REPORT_DIR}/root/logs" \
  "${REPORT_DIR}/root/outputs" \
  "${REPORT_DIR}/projects/http_project_demo/.rayexp" \
  "${REPORT_DIR}/projects/http_project_demo/artifacts" \
  "${REPORT_DIR}/projects/http_project_demo/logs" \
  "${REPORT_DIR}/projects/http_project_demo/outputs" \
  "${REPORT_DIR}/projects/stable_v2_demo/.rayexp" \
  "${REPORT_DIR}/projects/stable_v2_demo/artifacts" \
  "${REPORT_DIR}/projects/stable_v2_demo/logs" \
  "${REPORT_DIR}/projects/stable_v2_demo/outputs" \
  "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/.rayexp" \
  "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/artifacts" \
  "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/logs" \
  "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/outputs"

seed_project_state() {
  local project_name="$1"
  local source_dir="${APP_DIR}/examples/${project_name}/.rayexp"
  local target_dir="${REPORT_DIR}/projects/${project_name}/.rayexp"
  if [[ -f "${source_dir}/project.yaml" ]]; then
    cp -f "${source_dir}/project.yaml" "${target_dir}/project.yaml"
  fi
  if [[ -f "${source_dir}/state.yaml" ]]; then
    cp -f "${source_dir}/state.yaml" "${target_dir}/state.yaml"
  fi
}

seed_project_state "http_project_demo"
seed_project_state "stable_v2_demo"
seed_project_state "stable_v2_reward_shaping_exp"

set -o pipefail
docker run --rm \
  --name "rayexp-fulltest-${RUN_ID}" \
  --shm-size=2g \
  -v "${REPORT_DIR}/root/artifacts:/opt/rayexp/app/artifacts" \
  -v "${REPORT_DIR}/root/logs:/opt/rayexp/app/logs" \
  -v "${REPORT_DIR}/root/outputs:/opt/rayexp/app/outputs" \
  -v "${REPORT_DIR}/projects/http_project_demo/.rayexp:/opt/rayexp/app/examples/http_project_demo/.rayexp" \
  -v "${REPORT_DIR}/projects/http_project_demo/artifacts:/opt/rayexp/app/examples/http_project_demo/artifacts" \
  -v "${REPORT_DIR}/projects/http_project_demo/logs:/opt/rayexp/app/examples/http_project_demo/logs" \
  -v "${REPORT_DIR}/projects/http_project_demo/outputs:/opt/rayexp/app/examples/http_project_demo/outputs" \
  -v "${REPORT_DIR}/projects/stable_v2_demo/.rayexp:/opt/rayexp/app/examples/stable_v2_demo/.rayexp" \
  -v "${REPORT_DIR}/projects/stable_v2_demo/artifacts:/opt/rayexp/app/examples/stable_v2_demo/artifacts" \
  -v "${REPORT_DIR}/projects/stable_v2_demo/logs:/opt/rayexp/app/examples/stable_v2_demo/logs" \
  -v "${REPORT_DIR}/projects/stable_v2_demo/outputs:/opt/rayexp/app/examples/stable_v2_demo/outputs" \
  -v "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/.rayexp:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/.rayexp" \
  -v "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/artifacts:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/artifacts" \
  -v "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/logs:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/logs" \
  -v "${REPORT_DIR}/projects/stable_v2_reward_shaping_exp/outputs:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/outputs" \
  "${RAYEXP_IMAGE_NAME}" \
  bash -lc "scripts/run-test-suite" | tee "${REPORT_DIR}/test-suite.log"

echo "full test reports: ${REPORT_DIR}"
