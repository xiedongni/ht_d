#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${RELEASE_ROOT}/../.." && pwd)"
APP_DIR="${RELEASE_ROOT}/app"

rm -rf "${APP_DIR}"
mkdir -p "${APP_DIR}"

REPO_ROOT="${REPO_ROOT}" APP_DIR="${APP_DIR}" python - <<'PY'
import os
import shutil
from pathlib import Path
import yaml

repo_root = Path(os.environ["REPO_ROOT"])
app_dir = Path(os.environ["APP_DIR"])

tree_sources = [
    "src",
    "configs",
    "dockers/file_server",
    "scripts",
    "tests",
    "examples/http_project_demo",
    "examples/stable_v2_demo",
    "examples/stable_v2_reward_shaping_exp",
]
file_sources = [
    "README.md",
    "setup.py",
    "requirements.txt",
    "pytest.ini",
]
extra_files = [
    "examples/http_project_demo/.rayexp/project.yaml",
    "examples/http_project_demo/.rayexp/state.yaml",
    "examples/stable_v2_demo/.rayexp/project.yaml",
    "examples/stable_v2_demo/.rayexp/state.yaml",
    "examples/stable_v2_reward_shaping_exp/.rayexp/project.yaml",
    "examples/stable_v2_reward_shaping_exp/.rayexp/state.yaml",
]
ignore_names = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    ".cache",
    ".tmp_reward",
    "artifacts",
    "outputs",
    "logs",
    "tensorboard",
    "test_logs",
    "temp",
    "tmp",
}
ignore_relative_dirs = {
    ".rayexp/runtime",
    ".rayexp/cache",
    ".rayexp/plan_store",
    ".rayexp/job_store",
    "resources/RewardShaping-main",
}
ignore_relative_files = {
    "resources/RewardShaping-main.zip",
}


def should_ignore(path: Path, relative_root: Path) -> bool:
    rel = path.relative_to(relative_root)
    rel_text = rel.as_posix()
    if any(part in ignore_names for part in rel.parts):
        return True
    if rel_text in ignore_relative_dirs or rel_text in ignore_relative_files:
        return True
    if any(rel_text.startswith(f"{prefix}/") for prefix in ignore_relative_dirs):
        return True
    return False


for rel in tree_sources:
    src = repo_root / rel
    dest = app_dir / rel
    for candidate in src.rglob("*"):
        if should_ignore(candidate, src):
            continue
        target = dest / candidate.relative_to(src)
        if candidate.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif candidate.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate, target)

for rel in file_sources + extra_files:
    src = repo_root / rel
    if not src.exists():
        continue
    dest = app_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)

for rel in [
    "artifacts",
    "outputs",
    "logs",
    "examples/http_project_demo/artifacts",
    "examples/http_project_demo/outputs",
    "examples/http_project_demo/logs",
    "examples/stable_v2_demo/artifacts",
    "examples/stable_v2_demo/outputs",
    "examples/stable_v2_demo/logs",
    "examples/stable_v2_reward_shaping_exp/artifacts",
    "examples/stable_v2_reward_shaping_exp/outputs",
    "examples/stable_v2_reward_shaping_exp/logs",
]:
    (app_dir / rel).mkdir(parents=True, exist_ok=True)


def sanitize_project_yaml(project_path: Path) -> None:
    if not project_path.exists():
        return
    payload = yaml.safe_load(project_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        return

    system = payload.setdefault("system", {})
    if not isinstance(system, dict):
        return

    python_cfg = system.setdefault("python", {})
    if isinstance(python_cfg, dict):
        python_cfg["executable"] = None
        python_cfg["conda_env"] = None

    ray_cfg = system.setdefault("ray", {})
    if isinstance(ray_cfg, dict):
        ray_cfg["mode"] = "local"
        ray_cfg["address"] = ""
        ray_cfg.pop("jobs_api_py_executable", None)
        ray_cfg.pop("client_runtime_env", None)

    job_store = system.setdefault("job_store", {})
    if isinstance(job_store, dict):
        job_store["enabled"] = True
        job_store["backend"] = "filesystem"
        job_store["root_dir"] = "./artifacts/job_store"
        job_store.pop("bucket", None)
        job_store.pop("local_cache_dir", None)
        job_store.pop("s3", None)
        index_cfg = job_store.setdefault("index", {})
        if isinstance(index_cfg, dict):
            index_cfg["root_dir"] = "./artifacts/job_store/index"
            index_cfg["shard_count"] = int(index_cfg.get("shard_count") or 256)
            index_cfg["authoritative"] = bool(index_cfg.get("authoritative", True))

    artifact_storage = system.setdefault("artifact_storage", {})
    if isinstance(artifact_storage, dict):
        artifact_storage["enabled"] = True
        artifact_storage["backend"] = "filesystem"
        artifact_storage["root_dir"] = "./artifacts/persisted"
        artifact_storage.pop("bucket", None)
        artifact_storage.pop("local_cache_dir", None)
        artifact_storage.pop("s3", None)

    artifact_policy = system.setdefault("artifact_policy", {})
    if isinstance(artifact_policy, dict):
        artifact_policy["mode"] = "local_only"

    runtime_guards = system.get("runtime_guards", {})
    if isinstance(runtime_guards, dict):
        active_jobs = runtime_guards.get("active_jobs", {})
        if isinstance(active_jobs, dict):
            active_jobs["mode"] = "off"

    project_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False), encoding="utf-8")


for rel in [
    "examples/http_project_demo/.rayexp/project.yaml",
    "examples/stable_v2_demo/.rayexp/project.yaml",
    "examples/stable_v2_reward_shaping_exp/.rayexp/project.yaml",
]:
    sanitize_project_yaml(app_dir / rel)
PY

echo "release tree prepared at ${APP_DIR}"
