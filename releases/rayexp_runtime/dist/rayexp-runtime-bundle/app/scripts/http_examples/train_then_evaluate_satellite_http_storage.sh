#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
API_BASE_URL="${API_BASE_URL:-http://127.0.0.1:8000}"
FILE_SERVER_BASE_URL="${FILE_SERVER_BASE_URL:-http://127.0.0.1:8088}"
RAY_ADDRESS="${RAY_ADDRESS:-}"
RUN_ID="${RUN_ID:-satellite-http-$(date +%Y%m%d-%H%M%S)}"
REMOTE_STORAGE_ROOT="${REMOTE_STORAGE_ROOT:-demo/satellite-http-storage/${RUN_ID}}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rayrl-http-example.XXXXXX")"
KEEP_TMP="${KEEP_TMP:-0}"
TRAIN_PAYLOAD="${TMP_DIR}/train.json"
EVAL_PAYLOAD="${TMP_DIR}/evaluate.json"
TRAIN_SUBMIT_JSON="${TMP_DIR}/train_submit.json"
TRAIN_RESULT_JSON="${TMP_DIR}/train_result.json"
EVAL_SUBMIT_JSON="${TMP_DIR}/evaluate_submit.json"
EVAL_RESULT_JSON="${TMP_DIR}/evaluate_result.json"

cleanup() {
  if [[ "${KEEP_TMP}" == "1" ]]; then
    echo "KEEP_TMP=1, preserved temporary files at ${TMP_DIR}"
    return
  fi
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

json_get() {
  local path="$1"
  python -c '
import json
import sys

path = [item for item in sys.argv[1].split(".") if item]
value = json.load(sys.stdin)
for part in path:
    if isinstance(value, list) and part.isdigit():
        value = value[int(part)]
    else:
        value = value[part]
if isinstance(value, (dict, list)):
    print(json.dumps(value, ensure_ascii=False))
elif value is None:
    print("")
else:
    print(value)
' "$path"
}

poll_job_until_done() {
  local job_id="$1"
  local status_json status
  while true; do
    status_json="$(curl -fsS "${API_BASE_URL}/jobs/${job_id}")"
    status="$(printf '%s' "${status_json}" | json_get "data.status")"
    echo "job ${job_id} status=${status}" >&2
    case "${status}" in
      succeeded|failed|canceled|paused)
        return 0
        ;;
      submitted|running|pausing|canceling)
        sleep 2
        ;;
      *)
        echo "unexpected job status for ${job_id}: ${status}" >&2
        echo "${status_json}" >&2
        return 1
        ;;
    esac
  done
}

build_train_payload() {
  PROJECT_ROOT="${PROJECT_ROOT}" \
  FILE_SERVER_BASE_URL="${FILE_SERVER_BASE_URL}" \
  REMOTE_STORAGE_ROOT="${REMOTE_STORAGE_ROOT}" \
  RAY_ADDRESS="${RAY_ADDRESS}" \
  TMP_DIR="${TMP_DIR}" \
  python <<'PY' > "${TRAIN_PAYLOAD}"
import json
import os
from pathlib import Path

import yaml

project_root = Path(os.environ["PROJECT_ROOT"])
environment = yaml.safe_load((project_root / "configs/environment/mul_env_satellite_graph.yaml").read_text(encoding="utf-8"))
training = yaml.safe_load((project_root / "configs/training/multi_agent.yaml").read_text(encoding="utf-8"))

environment.update(
    {
        "max_episode_steps": 4,
        "propagation_workers": 1,
    }
)

training.update(
    {
        "total_timesteps": 64,
        "n_envs": 1,
        "n_steps": 8,
        "batch_size": 16,
        "n_epochs": 1,
        "tensorboard_log": None,
        "n_eval_episodes": 2,
    }
)
training["rllib"].update(
    {
        "disable_env_checking": True,
        "num_env_runners": 1,
        "num_envs_per_env_runner": 1,
        "num_cpus_per_env_runner": 1,
        "num_gpus_per_env_runner": 0,
        "num_learners": 0,
        "num_gpus_per_learner": 0,
        "train_batch_size": 16,
        "minibatch_size": 16,
        "rollout_fragment_length": 8,
    }
)

payload = {
    "task": "train",
    "ray": {
        "address": os.environ["RAY_ADDRESS"] or None,
        "remote": {
            "num_cpus_per_task": 1,
            "num_gpus_per_task": 0,
        },
    },
    "environment": environment,
    "training": training,
    "evaluation": {
        "num_episodes": 2,
    },
    "service": {
        "disable_train_runtime_env": True,
        "iteration_sleep_seconds": 0.0,
    },
    "storage": {
        "enabled": True,
        "backend": "http_file_server",
        "root_dir": os.environ["REMOTE_STORAGE_ROOT"],
        "local_cache_dir": str(Path(os.environ["TMP_DIR"]) / "local_cache"),
        "file_server": {
            "base_url": os.environ["FILE_SERVER_BASE_URL"],
        },
    },
}

print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
}

build_evaluate_payload() {
  local model_url="$1"
  PROJECT_ROOT="${PROJECT_ROOT}" \
  FILE_SERVER_BASE_URL="${FILE_SERVER_BASE_URL}" \
  REMOTE_STORAGE_ROOT="${REMOTE_STORAGE_ROOT}" \
  RAY_ADDRESS="${RAY_ADDRESS}" \
  TMP_DIR="${TMP_DIR}" \
  MODEL_URL="${model_url}" \
  python <<'PY' > "${EVAL_PAYLOAD}"
import json
import os
from pathlib import Path

import yaml

project_root = Path(os.environ["PROJECT_ROOT"])
environment = yaml.safe_load((project_root / "configs/environment/mul_env_satellite_graph.yaml").read_text(encoding="utf-8"))
training = yaml.safe_load((project_root / "configs/training/multi_agent.yaml").read_text(encoding="utf-8"))

environment.update(
    {
        "max_episode_steps": 4,
        "propagation_workers": 1,
    }
)

training.update(
    {
        "total_timesteps": 64,
        "n_envs": 1,
        "n_steps": 8,
        "batch_size": 16,
        "n_epochs": 1,
        "tensorboard_log": None,
        "n_eval_episodes": 2,
    }
)
training["rllib"].update(
    {
        "disable_env_checking": True,
        "num_env_runners": 1,
        "num_envs_per_env_runner": 1,
        "num_cpus_per_env_runner": 1,
        "num_gpus_per_env_runner": 0,
        "num_learners": 0,
        "num_gpus_per_learner": 0,
        "train_batch_size": 16,
        "minibatch_size": 16,
        "rollout_fragment_length": 8,
    }
)

payload = {
    "task": "evaluate",
    "ray": {
        "address": os.environ["RAY_ADDRESS"] or None,
        "remote": {
            "num_cpus_per_task": 1,
            "num_gpus_per_task": 0,
        },
    },
    "environment": environment,
    "training": training,
    "model_path": os.environ["MODEL_URL"],
    "evaluation": {
        "num_episodes": 2,
    },
    "service": {
        "disable_train_runtime_env": True,
        "iteration_sleep_seconds": 0.0,
    },
    "storage": {
        "enabled": True,
        "backend": "http_file_server",
        "root_dir": os.environ["REMOTE_STORAGE_ROOT"],
        "local_cache_dir": str(Path(os.environ["TMP_DIR"]) / "local_cache"),
        "file_server": {
            "base_url": os.environ["FILE_SERVER_BASE_URL"],
        },
    },
}

print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
}

echo "API_BASE_URL=${API_BASE_URL}"
echo "FILE_SERVER_BASE_URL=${FILE_SERVER_BASE_URL}"
echo "REMOTE_STORAGE_ROOT=${REMOTE_STORAGE_ROOT}"
echo "TMP_DIR=${TMP_DIR}"
echo "KEEP_TMP=${KEEP_TMP}"

build_train_payload
curl -fsS -X POST "${API_BASE_URL}/train/async" \
  -H 'Content-Type: application/json' \
  --data @"${TRAIN_PAYLOAD}" > "${TRAIN_SUBMIT_JSON}"

TRAIN_JOB_ID="$(json_get "data.job_id" < "${TRAIN_SUBMIT_JSON}")"
echo "train job_id=${TRAIN_JOB_ID}"
poll_job_until_done "${TRAIN_JOB_ID}"

curl -fsS "${API_BASE_URL}/jobs/${TRAIN_JOB_ID}/result" > "${TRAIN_RESULT_JSON}"
TRAIN_STATUS="$(json_get "data.status" < "${TRAIN_RESULT_JSON}")"
if [[ "${TRAIN_STATUS}" != "succeeded" ]]; then
  echo "train job failed" >&2
  cat "${TRAIN_RESULT_JSON}" >&2
  exit 1
fi

MODEL_URL="$(json_get "data.result.model_path" < "${TRAIN_RESULT_JSON}")"
TRAIN_ARTIFACT_INDEX_URL="$(json_get "data.result.artifact_index_path" < "${TRAIN_RESULT_JSON}")"
echo "train model_url=${MODEL_URL}"
echo "train artifact_index_url=${TRAIN_ARTIFACT_INDEX_URL}"

build_evaluate_payload "${MODEL_URL}"
curl -fsS -X POST "${API_BASE_URL}/evaluate" \
  -H 'Content-Type: application/json' \
  --data @"${EVAL_PAYLOAD}" > "${EVAL_SUBMIT_JSON}"

EVAL_JOB_ID="$(json_get "data.job_id" < "${EVAL_SUBMIT_JSON}")"
echo "evaluate job_id=${EVAL_JOB_ID}"
poll_job_until_done "${EVAL_JOB_ID}"

curl -fsS "${API_BASE_URL}/jobs/${EVAL_JOB_ID}/result" > "${EVAL_RESULT_JSON}"
EVAL_STATUS="$(json_get "data.status" < "${EVAL_RESULT_JSON}")"
if [[ "${EVAL_STATUS}" != "succeeded" ]]; then
  echo "evaluate job failed" >&2
  cat "${EVAL_RESULT_JSON}" >&2
  exit 1
fi

EVAL_OUTPUT_URL="$(json_get "data.result.output_path" < "${EVAL_RESULT_JSON}")"
EVAL_ARTIFACT_INDEX_URL="$(json_get "data.result.artifact_index_path" < "${EVAL_RESULT_JSON}")"
MEAN_REWARD="$(json_get "data.result.mean_reward" < "${EVAL_RESULT_JSON}")"

echo "evaluate output_url=${EVAL_OUTPUT_URL}"
echo "evaluate artifact_index_url=${EVAL_ARTIFACT_INDEX_URL}"
echo "evaluate mean_reward=${MEAN_REWARD}"

echo
echo "train submit json: ${TRAIN_SUBMIT_JSON}"
echo "train result json: ${TRAIN_RESULT_JSON}"
echo "evaluate submit json: ${EVAL_SUBMIT_JSON}"
echo "evaluate result json: ${EVAL_RESULT_JSON}"
