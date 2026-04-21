#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${SCRIPT_DIR}/env"

if [[ ! -f "${ENV_FILE}" ]]; then
  cp "${SCRIPT_DIR}/env.example" "${ENV_FILE}"
fi

# shellcheck disable=SC1090
source "${ENV_FILE}"

RAYEXP_BASE_DIR="${RAYEXP_BASE_DIR:-/opt/rayexp-runtime}"
RAYEXP_IMAGE_NAME="${RAYEXP_IMAGE_NAME:-rayexp-runtime:release}"
RAYEXP_CONTAINER_NAME="${RAYEXP_CONTAINER_NAME:-rayexp-service}"
RAYEXP_HOST_PORT="${RAYEXP_HOST_PORT:-18083}"
RAYEXP_CONTAINER_PORT="${RAYEXP_CONTAINER_PORT:-18083}"
RAYEXP_KEEP_TEST_REPORTS="${RAYEXP_KEEP_TEST_REPORTS:-2}"
IMAGE_ARCHIVE="${BUNDLE_ROOT}/image/rayexp-runtime-image.tar.gz"
DOCKERFILE_PATH="${BUNDLE_ROOT}/Dockerfile"
APP_DIR="${BUNDLE_ROOT}/app"

install_docker() {
  local has_docker=0
  local docker_version=""

  if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then
      docker_version="$(docker version --format '{{.Server.Version}}' 2>/dev/null || true)"
      if [[ -n "${docker_version}" && ! "${docker_version}" =~ ^1\.13\. ]]; then
        return
      fi
    fi
    has_docker=1
  fi

  if ! command -v curl >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
      apt-get update
      apt-get install -y curl
    elif command -v dnf >/dev/null 2>&1; then
      dnf install -y curl
    elif command -v yum >/dev/null 2>&1; then
      yum install -y curl
    else
      echo "missing package manager to install curl" >&2
      exit 1
    fi
  fi

  if command -v apt-get >/dev/null 2>&1; then
    if [[ "${has_docker}" == "0" ]]; then
      apt-get update
      apt-get install -y docker.io
    fi
  elif command -v dnf >/dev/null 2>&1 || command -v yum >/dev/null 2>&1; then
    local pkg_cmd="yum"
    if command -v dnf >/dev/null 2>&1; then
      pkg_cmd="dnf"
    fi
    curl -fsSL https://mirrors.aliyun.com/docker-ce/linux/centos/docker-ce.repo -o /etc/yum.repos.d/docker-ce.repo
    sed -i 's+download.docker.com+mirrors.aliyun.com/docker-ce+g' /etc/yum.repos.d/docker-ce.repo
    ${pkg_cmd} remove -y docker docker-client docker-common >/dev/null 2>&1 || true
    ${pkg_cmd} install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  elif [[ "${has_docker}" == "0" ]]; then
    curl -fsSL https://get.docker.com | sh
  fi

  mkdir -p /etc/docker
  cat >/etc/docker/daemon.json <<'EOF'
{
  "registry-mirrors": ["https://docker.m.daocloud.io"],
  "ipv6": false
}
EOF

  if command -v systemctl >/dev/null 2>&1; then
    systemctl enable --now docker || true
    systemctl restart docker || true
  fi
  if ! docker info >/dev/null 2>&1; then
    service docker start || true
  fi
  if ! docker info >/dev/null 2>&1; then
    nohup dockerd >/var/log/rayexp-dockerd.log 2>&1 &
    sleep 5
  fi
  if ! docker info >/dev/null 2>&1; then
    echo "docker daemon is not available after installation/startup" >&2
    exit 1
  fi
}

prepare_dirs() {
  mkdir -p \
    "${RAYEXP_BASE_DIR}/data/root/artifacts" \
    "${RAYEXP_BASE_DIR}/data/root/logs" \
    "${RAYEXP_BASE_DIR}/data/root/outputs" \
    "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/.rayexp" \
    "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/artifacts" \
    "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/logs" \
    "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/outputs" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/.rayexp" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/artifacts" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/logs" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/outputs" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/.rayexp" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/artifacts" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/logs" \
    "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/outputs" \
    "${RAYEXP_BASE_DIR}/test-reports"
}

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

cleanup_docker_space() {
  docker rm -f "${RAYEXP_CONTAINER_NAME}" >/dev/null 2>&1 || true
  docker ps -a --filter "name=rayexp-fulltest-" --format '{{.ID}}' | xargs -r docker rm -f >/dev/null 2>&1 || true
  docker image rm -f "${RAYEXP_IMAGE_NAME}" >/dev/null 2>&1 || true
  docker image prune -f >/dev/null 2>&1 || true
  docker builder prune -af >/dev/null 2>&1 || true
}

seed_project_state() {
  local project_name="$1"
  local source_dir="${APP_DIR}/examples/${project_name}/.rayexp"
  local target_dir="${RAYEXP_BASE_DIR}/data/projects/${project_name}/.rayexp"
  mkdir -p "${target_dir}"
  if [[ -f "${source_dir}/project.yaml" ]]; then
    cp -f "${source_dir}/project.yaml" "${target_dir}/project.yaml"
  fi
  if [[ -f "${source_dir}/state.yaml" ]]; then
    cp -f "${source_dir}/state.yaml" "${target_dir}/state.yaml"
  fi
}

install_docker
prepare_dirs
cleanup_old_reports
cleanup_docker_space
seed_project_state "http_project_demo"
seed_project_state "stable_v2_demo"
seed_project_state "stable_v2_reward_shaping_exp"

if [[ -f "${IMAGE_ARCHIVE}" ]]; then
  gunzip -c "${IMAGE_ARCHIVE}" | docker load
elif [[ -f "${DOCKERFILE_PATH}" && -d "${APP_DIR}" ]]; then
  docker build -t "${RAYEXP_IMAGE_NAME}" "${BUNDLE_ROOT}"
else
  echo "missing image archive and Docker build context under ${BUNDLE_ROOT}" >&2
  exit 1
fi

docker run -d \
  --name "${RAYEXP_CONTAINER_NAME}" \
  --restart unless-stopped \
  --shm-size=2g \
  -p "${RAYEXP_HOST_PORT}:${RAYEXP_CONTAINER_PORT}" \
  -e HTTP_SERVICE_PORT="${RAYEXP_CONTAINER_PORT}" \
  -v "${RAYEXP_BASE_DIR}/data/root/artifacts:/opt/rayexp/app/artifacts" \
  -v "${RAYEXP_BASE_DIR}/data/root/logs:/opt/rayexp/app/logs" \
  -v "${RAYEXP_BASE_DIR}/data/root/outputs:/opt/rayexp/app/outputs" \
  -v "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/.rayexp:/opt/rayexp/app/examples/http_project_demo/.rayexp" \
  -v "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/artifacts:/opt/rayexp/app/examples/http_project_demo/artifacts" \
  -v "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/logs:/opt/rayexp/app/examples/http_project_demo/logs" \
  -v "${RAYEXP_BASE_DIR}/data/projects/http_project_demo/outputs:/opt/rayexp/app/examples/http_project_demo/outputs" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/.rayexp:/opt/rayexp/app/examples/stable_v2_demo/.rayexp" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/artifacts:/opt/rayexp/app/examples/stable_v2_demo/artifacts" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/logs:/opt/rayexp/app/examples/stable_v2_demo/logs" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_demo/outputs:/opt/rayexp/app/examples/stable_v2_demo/outputs" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/.rayexp:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/.rayexp" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/artifacts:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/artifacts" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/logs:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/logs" \
  -v "${RAYEXP_BASE_DIR}/data/projects/stable_v2_reward_shaping_exp/outputs:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/outputs" \
  "${RAYEXP_IMAGE_NAME}"

echo "service installed as container ${RAYEXP_CONTAINER_NAME}"
echo "health url: http://127.0.0.1:${RAYEXP_HOST_PORT}/health"
