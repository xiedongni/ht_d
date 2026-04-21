#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${PROJECT_ROOT}/dockers/ray_cluster"

IMAGE_REPO="${IMAGE_REPO:-rayproject/ray}"
IMAGE_TAG="${IMAGE_TAG:-2.54.1-py310.19-custom-r3}"
IMAGE_REF="${IMAGE_REPO}:${IMAGE_TAG}"
ARCHIVE_NAME="${ARCHIVE_NAME:-ray-2.54.1-py310.19-custom-r3.tar}"
ARCHIVE_PATH="${ARCHIVE_PATH:-/tmp/${ARCHIVE_NAME}}"
LOCAL_ARCHIVE_PATH="${LOCAL_ARCHIVE_PATH:-/tmp/${ARCHIVE_NAME}}"

PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-}"

HEAD_HOST="${HEAD_HOST:-192.168.99.242}"
WORKER_HOSTS="${WORKER_HOSTS:-192.168.99.240 192.168.99.241}"
SSH_USER="${SSH_USER:-star}"
HEAD_PASSWORD="${HEAD_PASSWORD:-}"
WORKER_PASSWORD="${WORKER_PASSWORD:-}"
HEAD_SUDO_PASSWORD="${HEAD_SUDO_PASSWORD:-${HEAD_PASSWORD}}"
WORKER_SUDO_PASSWORD="${WORKER_SUDO_PASSWORD:-${WORKER_PASSWORD}}"
RAY_NAMESPACE="${RAY_NAMESPACE:-default}"
RAYCLUSTER_NAME="${RAYCLUSTER_NAME:-raycluster-kuberay}"

if [[ -z "${HEAD_PASSWORD}" || -z "${WORKER_PASSWORD}" ]]; then
  echo "HEAD_PASSWORD and WORKER_PASSWORD are required" >&2
  exit 1
fi

_sshpass_ssh() {
  local password="$1"
  shift
  sshpass -p "${password}" ssh -o StrictHostKeyChecking=no "${SSH_USER}@$1" "${@:2}"
}

_sshpass_scp() {
  local password="$1"
  shift
  sshpass -p "${password}" scp -o StrictHostKeyChecking=no "$@"
}

echo "[1/5] syncing docker build assets to ${HEAD_HOST}"
_sshpass_ssh "${HEAD_PASSWORD}" "${HEAD_HOST}" "rm -rf /tmp/ht-exp-ray-cluster-build && mkdir -p /tmp/ht-exp-ray-cluster-build"
_sshpass_scp "${HEAD_PASSWORD}" -r "${BUILD_DIR}/." "${SSH_USER}@${HEAD_HOST}:/tmp/ht-exp-ray-cluster-build/"

echo "[2/5] building ${IMAGE_REF} on ${HEAD_HOST}"
_sshpass_ssh "${HEAD_PASSWORD}" "${HEAD_HOST}" "\
  docker build \
    --build-arg PIP_INDEX_URL='${PIP_INDEX_URL}' \
    --build-arg PIP_EXTRA_INDEX_URL='${PIP_EXTRA_INDEX_URL}' \
    -t '${IMAGE_REF}' /tmp/ht-exp-ray-cluster-build"

echo "[3/5] exporting docker image archive on ${HEAD_HOST}"
_sshpass_ssh "${HEAD_PASSWORD}" "${HEAD_HOST}" "docker save -o '${ARCHIVE_PATH}' '${IMAGE_REF}'"
rm -f "${LOCAL_ARCHIVE_PATH}"
_sshpass_scp "${HEAD_PASSWORD}" "${SSH_USER}@${HEAD_HOST}:${ARCHIVE_PATH}" "${LOCAL_ARCHIVE_PATH}"

for host in ${WORKER_HOSTS}; do
  echo "[4/5] copying archive to ${host}"
  _sshpass_scp "${WORKER_PASSWORD}" "${LOCAL_ARCHIVE_PATH}" "${SSH_USER}@${host}:${ARCHIVE_PATH}"
done

echo "[4/5] importing image into k3s containerd on all ray nodes"
_sshpass_ssh "${HEAD_PASSWORD}" "${HEAD_HOST}" "echo '${HEAD_SUDO_PASSWORD}' | sudo -S /usr/local/bin/k3s ctr -n k8s.io images import '${ARCHIVE_PATH}'"
for host in ${WORKER_HOSTS}; do
  _sshpass_ssh "${WORKER_PASSWORD}" "${host}" "echo '${WORKER_SUDO_PASSWORD}' | sudo -S /usr/local/bin/k3s ctr -n k8s.io images import '${ARCHIVE_PATH}'"
done

echo "[5/5] patching RayCluster image and removing postStart bootstrap hooks"
_sshpass_ssh "${HEAD_PASSWORD}" "${HEAD_HOST}" "cat <<'EOF' >/tmp/raycluster-image-patch.json
[
  {\"op\":\"replace\",\"path\":\"/spec/headGroupSpec/template/spec/containers/0/image\",\"value\":\"${IMAGE_REF}\"},
  {\"op\":\"replace\",\"path\":\"/spec/headGroupSpec/template/spec/containers/0/imagePullPolicy\",\"value\":\"IfNotPresent\"},
  {\"op\":\"remove\",\"path\":\"/spec/headGroupSpec/template/spec/containers/0/lifecycle\"},
  {\"op\":\"replace\",\"path\":\"/spec/workerGroupSpecs/0/template/spec/containers/0/image\",\"value\":\"${IMAGE_REF}\"},
  {\"op\":\"replace\",\"path\":\"/spec/workerGroupSpecs/0/template/spec/containers/0/imagePullPolicy\",\"value\":\"IfNotPresent\"},
  {\"op\":\"remove\",\"path\":\"/spec/workerGroupSpecs/0/template/spec/containers/0/lifecycle\"}
]
EOF
kubectl patch raycluster -n '${RAY_NAMESPACE}' '${RAYCLUSTER_NAME}' --type json --patch-file /tmp/raycluster-image-patch.json
kubectl delete pod -n '${RAY_NAMESPACE}' -l ray.io/cluster='${RAYCLUSTER_NAME}'
kubectl wait --for=condition=Ready pod -n '${RAY_NAMESPACE}' -l ray.io/cluster='${RAYCLUSTER_NAME}' --timeout=900s
kubectl exec -n '${RAY_NAMESPACE}' \$(kubectl get pod -n '${RAY_NAMESPACE}' -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}') -- bash -lc '/opt/python31019/bin/python3 /tmp/verify_cluster_python.py'"

echo "rollout submitted: ${IMAGE_REF}"
