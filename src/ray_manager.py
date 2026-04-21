from __future__ import annotations

import os
import json
import copy
import time
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import ray
from ray._private.runtime_env import packaging as ray_packaging

from src.config_runtime import deep_merge_dicts
from src.http_file_storage import HTTPFileStorageClient, join_remote_path, normalize_remote_path
from src.object_storage import OBJECT_STORAGE_BACKENDS, ObjectStorageClient, join_object_key
from src.runtime_extensions import build_remote_runtime_env


PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CURRENT_RUNTIME_ENV_SIGNATURE: Optional[str] = None

_RUNTIME_ENV_LIST_KEYS = {"py_modules", "excludes"}
_SUPPORTED_RUNTIME_ENV_REMOTE_URIS = (
    "http://",
    "https://",
    "s3://",
    "gs://",
    "gcs://",
    "azure://",
    "file://",
)

_DEFAULT_SERVICE_PIP = [
    "numpy==1.26.4",
    "omegaconf==2.3.0",
    "PyYAML==6.0.3",
    "pandas==2.3.3",
    "pyarrow==23.0.1",
    "redis==5.2.1",
]

_DEFAULT_RLLIB_PIP = [
    f"ray[rllib]=={ray.__version__}",
    "dm-tree==0.1.9",
    "gymnasium==1.1.1",
    "lz4==4.4.5",
    "ormsgpack==1.7.0",
]

_DEFAULT_RUNTIME_ENV_EXCLUDES = [
    ".git",
    ".venv",
    ".cache",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".coverage",
    "artifacts",
    "logs",
    "outputs",
    ".rayexp/runtime",
]

_DEFAULT_ORBITAL_ENV_PIP = [
    "scipy==1.15.3",
    "astropy==5.3.4",
    "poliastro==0.17.0",
    "numba==0.63.1",
    "sgp4==2.25",
    "networkx==3.4.2",
]

_RUNTIME_ENV_PACKAGE_CACHE = PROJECT_ROOT / ".cache" / "runtime_env_packages"
_RUNTIME_ENV_BUNDLE_CACHE = PROJECT_ROOT / ".cache" / "runtime_env_bundles"
_RAY_CLIENT_RUNTIME_ENV_PIN_PATCH_LOCK = threading.Lock()
_RAY_CLIENT_RUNTIME_ENV_PIN_PATCHED = False
_REMOTE_RUNTIME_ENV_URI_CACHE: Dict[str, Dict[str, Any]] = {}
_REMOTE_RUNTIME_ENV_URI_CACHE_LOCK = threading.Lock()

_HTTP_FILE_SERVER_BACKENDS = {"http", "http_file_server", "file_server_http"}
_REMOTE_RUNTIME_ENV_BUNDLE_SUBDIR = "runtime_env_bundles"


def _configure_remote_ray_client_process_env(ray_address: Optional[str], config: Optional[Dict] = None) -> None:
    if not _is_remote_ray_client_address(ray_address, config):
        return
    # Some imports in our training stack set RAY_CLIENT_MODE=0 as a process-wide
    # side effect. That breaks explicit `ray://...` connections and makes the
    # Ray client specific server fail during startup, even when runtime_env is
    # empty. For explicit remote Ray Client usage we should let `ray.init()`
    # choose client mode from the address instead of inheriting that flag.
    os.environ.pop("RAY_CLIENT_MODE", None)
    # Ray Client can start a specific server via subprocess fork from a
    # multithreaded gRPC process. On our Ray 2.54.1 cluster this can trip a
    # fatal gRPC epoll fork assertion, while disabling gRPC fork support keeps
    # the client-server startup stable.
    os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "0")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _is_rllib_training_config(config: Optional[Dict]) -> bool:
    if not isinstance(config, dict):
        return False
    training_cfg = config.get("training", {})
    if not isinstance(training_cfg, dict):
        return False
    module_name = str(training_cfg.get("module") or "")
    component_name = str(training_cfg.get("name") or training_cfg.get("class") or "")
    algorithm_name = str(training_cfg.get("algorithm") or "").upper()
    return (
        module_name == "src.impl.rllib_rl"
        or component_name == "RLlibRL"
        or algorithm_name in {"PPO", "DQN", "SAC"}
    )


def describe_actor_resource_policy(config: Optional[Dict] = None) -> Dict[str, Any]:
    remote_cfg = config.get("ray", {}).get("remote", {}) if isinstance(config, dict) else {}
    training_cfg = config.get("training", {}) if isinstance(config, dict) else {}
    rllib_cfg = training_cfg.get("rllib", {}) if isinstance(training_cfg, dict) else {}

    requested_num_cpus = _safe_float(remote_cfg.get("num_cpus_per_task", 1), 1.0)
    requested_num_gpus = _safe_float(remote_cfg.get("num_gpus_per_task", 0), 0.0)

    num_env_runners = _safe_int(
        rllib_cfg.get("num_env_runners", training_cfg.get("n_envs", training_cfg.get("num_envs", 1))),
        1,
    )
    inner_num_gpus = _safe_float(rllib_cfg.get("num_gpus", 0), 0.0)
    num_gpus_per_env_runner = _safe_float(rllib_cfg.get("num_gpus_per_env_runner", 0), 0.0)
    num_learners = _safe_int(rllib_cfg.get("num_learners", 0), 0)
    num_gpus_per_learner = _safe_float(rllib_cfg.get("num_gpus_per_learner", 0), 0.0)

    inner_gpu_requests = {
        "num_gpus": inner_num_gpus,
        "num_env_runners": max(0, num_env_runners),
        "num_gpus_per_env_runner": num_gpus_per_env_runner,
        "env_runner_gpu_total": max(0, num_env_runners) * max(0.0, num_gpus_per_env_runner),
        "num_learners": max(0, num_learners),
        "num_gpus_per_learner": num_gpus_per_learner,
        "learner_gpu_total": max(0, num_learners) * max(0.0, num_gpus_per_learner),
    }
    inner_gpu_requests["total_gpu_request"] = (
        max(0.0, inner_num_gpus)
        + inner_gpu_requests["env_runner_gpu_total"]
        + inner_gpu_requests["learner_gpu_total"]
    )
    inner_uses_gpu = _is_rllib_training_config(config) and inner_gpu_requests["total_gpu_request"] > 0
    inner_uses_local_algorithm_gpu = _is_rllib_training_config(config) and max(0.0, inner_num_gpus) > 0
    inner_uses_distributed_gpu = _is_rllib_training_config(config) and (
        inner_gpu_requests["env_runner_gpu_total"] > 0 or inner_gpu_requests["learner_gpu_total"] > 0
    )

    actor_gpu_policy = str(remote_cfg.get("actor_gpu_policy") or "auto").strip().lower()
    pin_actor_to_gpu_node = bool(remote_cfg.get("pin_actor_to_gpu_node_when_inner_gpu_used", True))
    gpu_node_resource_key = str(remote_cfg.get("gpu_node_resource_key") or "accelerator_type:G").strip()
    gpu_node_resource_amount = _safe_float(remote_cfg.get("gpu_node_resource_amount", 0.001), 0.001)
    effective_num_gpus = requested_num_gpus
    policy_reason = "requested"
    duplicate_gpu_avoided = False
    if actor_gpu_policy == "auto" and requested_num_gpus > 0 and inner_uses_distributed_gpu:
        effective_num_gpus = 0.0
        policy_reason = "outer_actor_gpu_disabled_due_to_inner_rllib_gpu_request"
        duplicate_gpu_avoided = True
    elif actor_gpu_policy == "auto" and requested_num_gpus <= 0 and inner_uses_local_algorithm_gpu:
        effective_num_gpus = max(effective_num_gpus, inner_num_gpus)
        policy_reason = "outer_actor_gpu_inferred_from_local_rllib_gpu"

    placement_resources: Dict[str, float] = {}
    pinned_to_gpu_node = False
    if inner_uses_gpu and effective_num_gpus <= 0 and pin_actor_to_gpu_node and gpu_node_resource_key and gpu_node_resource_amount > 0:
        placement_resources[gpu_node_resource_key] = gpu_node_resource_amount
        pinned_to_gpu_node = True
        if duplicate_gpu_avoided:
            policy_reason = "outer_actor_gpu_disabled_and_pinned_to_gpu_node_due_to_inner_rllib_gpu_request"
        else:
            policy_reason = "actor_pinned_to_gpu_node_due_to_inner_rllib_gpu_request"
    elif actor_gpu_policy == "auto" and requested_num_gpus > 0 and inner_uses_local_algorithm_gpu:
        policy_reason = "outer_actor_gpu_retained_for_local_rllib_gpu"

    return {
        "requested_num_cpus": requested_num_cpus,
        "requested_num_gpus": requested_num_gpus,
        "effective_num_cpus": requested_num_cpus,
        "effective_num_gpus": effective_num_gpus,
        "actor_gpu_policy": actor_gpu_policy,
        "duplicate_gpu_avoided": duplicate_gpu_avoided,
        "policy_reason": policy_reason,
        "inner_uses_gpu": inner_uses_gpu,
        "inner_uses_local_algorithm_gpu": inner_uses_local_algorithm_gpu,
        "inner_uses_distributed_gpu": inner_uses_distributed_gpu,
        "pinned_to_gpu_node": pinned_to_gpu_node,
        "placement_resources": placement_resources,
        "inner_gpu_requests": inner_gpu_requests,
    }


def _current_gcs_address() -> Optional[str]:
    if not ray.is_initialized():
        return None
    try:
        return ray.get_runtime_context().gcs_address
    except Exception:
        return None


def _dedupe_list(values: Any) -> list:
    if values is None:
        return []
    if isinstance(values, (str, bytes)):
        items = [values]
    elif isinstance(values, list):
        items = values
    elif isinstance(values, tuple):
        items = list(values)
    else:
        raise TypeError(f"runtime_env list field must be a list/tuple/string, got {type(values)!r}")

    deduped = []
    seen = set()
    for item in items:
        key = json.dumps(item, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(copy.deepcopy(item))
    return deduped


def _merge_runtime_env_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in _RUNTIME_ENV_LIST_KEYS:
            merged[key] = _dedupe_list(merged.get(key, [])) + [
                item for item in _dedupe_list(value)
                if json.dumps(item, sort_keys=True, default=str)
                not in {json.dumps(existing, sort_keys=True, default=str) for existing in _dedupe_list(merged.get(key, []))}
            ]
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _dedupe_packages(packages: Any) -> list[str]:
    normalized = []
    seen = set()
    for item in _dedupe_list(packages):
        text = str(item).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized


def _is_remote_runtime_env_uri(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(_SUPPORTED_RUNTIME_ENV_REMOTE_URIS)


def _is_supported_remote_py_module_uri(value: Any) -> bool:
    if not _is_remote_runtime_env_uri(value):
        return False
    normalized = str(value).strip().split("?", 1)[0].split("#", 1)[0].lower()
    return normalized.endswith((".zip", ".whl"))


def _configured_runtime_env_spec(config: Optional[Dict]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    ray_cfg = config.get("ray", {})
    return copy.deepcopy(ray_cfg.get("runtime_env", {})) if isinstance(ray_cfg.get("runtime_env"), dict) else {}


def _explicit_working_dir(config: Optional[Dict]) -> Optional[str]:
    runtime_env = _configured_runtime_env_spec(config)
    working_dir = runtime_env.get("working_dir")
    if not isinstance(working_dir, str):
        runtime_extensions = config.get("runtime_extensions", {}) if isinstance(config, dict) else {}
        resolved_workspaces = runtime_extensions.get("resolved_workspaces", []) or []
        for workspace in resolved_workspaces:
            runtime_env_cfg = workspace.get("runtime_env", {}) if isinstance(workspace, dict) else {}
            if bool(runtime_env_cfg.get("working_dir", False)):
                return str(workspace.get("local_path") or ".")
        return None
    normalized = working_dir.strip()
    return normalized or None


def _merge_dependency_spec(spec: Any, extra_packages: Any) -> Any:
    packages = _dedupe_packages(extra_packages)
    if not packages:
        return spec

    if spec is None:
        return packages
    if isinstance(spec, (list, tuple)):
        return _dedupe_packages(list(spec) + packages)
    if isinstance(spec, dict):
        merged = copy.deepcopy(spec)
        merged["packages"] = _dedupe_packages(list(merged.get("packages", [])) + packages)
        return merged
    if isinstance(spec, str):
        return spec
    raise TypeError(f"runtime_env dependency spec must be list/tuple/dict/str, got {type(spec)!r}")


def _project_code_runtime_env(config: Optional[Dict]) -> Dict[str, Any]:
    if _explicit_working_dir(config):
        return {"py_modules": [PROJECT_ROOT.as_posix()]}
    return {"working_dir": PROJECT_ROOT.as_posix()}


def _base_connection_runtime_env() -> Dict[str, Any]:
    return {
        "env_vars": {
            "PYTHONPATH": f"{PROJECT_ROOT}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
        },
        "excludes": list(_DEFAULT_RUNTIME_ENV_EXCLUDES),
    }


def _resolved_workspace_py_modules(config: Optional[Dict]) -> list[str]:
    if not isinstance(config, dict):
        return []
    runtime_extensions = config.get("runtime_extensions", {}) if isinstance(config.get("runtime_extensions"), dict) else {}

    py_modules: list[str] = []
    resolved_workspaces = runtime_extensions.get("resolved_workspaces", []) or []
    for workspace in resolved_workspaces:
        if not isinstance(workspace, dict):
            continue
        runtime_env_cfg = workspace.get("runtime_env", {}) if isinstance(workspace.get("runtime_env"), dict) else {}
        if not bool(runtime_env_cfg.get("py_modules", True)):
            continue
        python_paths = [str(path).strip() for path in workspace.get("python_paths", []) if str(path).strip()]
        if python_paths:
            py_modules.extend(python_paths)
            continue
        local_path = str(workspace.get("local_path") or "").strip()
        if local_path:
            py_modules.append(local_path)

    def _dedupe_paths(values: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for item in values:
            text = str(item).strip()
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            deduped.append(text)
        return deduped

    if py_modules:
        return _dedupe_paths(py_modules)

    workspaces = runtime_extensions.get("workspaces", []) or []
    for workspace in workspaces:
        if not isinstance(workspace, dict):
            continue
        runtime_env_cfg = workspace.get("runtime_env", {}) if isinstance(workspace.get("runtime_env"), dict) else {}
        if not bool(runtime_env_cfg.get("py_modules", True)):
            continue
        uri = workspace.get("uri") or workspace.get("path")
        if _is_supported_remote_py_module_uri(uri):
            py_modules.append(str(uri))
            continue
        if not isinstance(uri, str) or not uri.startswith("file://"):
            continue
        local_root = Path(uri.replace("file://", "", 1)).expanduser()
        python_paths = [str(path).strip() for path in workspace.get("python_paths", []) if str(path).strip()]
        if python_paths:
            for entry in python_paths:
                candidate = (local_root / entry).resolve() if entry not in {"", "."} else local_root.resolve()
                py_modules.append(candidate.as_posix())
        else:
            py_modules.append(local_root.resolve().as_posix())
    return _dedupe_paths(py_modules)


def _skip_runtime_env_on_connect() -> bool:
    value = str(os.environ.get("RAYRL_SKIP_RUNTIME_ENV_ON_CONNECT", "")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _filter_inheritable_py_modules(values: Any) -> list:
    inheritable = []
    for item in _dedupe_list(values):
        if _is_supported_remote_py_module_uri(item):
            inheritable.append(copy.deepcopy(item))
    return inheritable


def _runtime_env_requires_dependency_install(config: Optional[Dict]) -> bool:
    return _uses_external_ray_cluster(config) and _ray_dependency_strategy(config) == "runtime_env"


def _actor_runtime_env_should_include_pip(config: Optional[Dict]) -> bool:
    if not isinstance(config, dict):
        return False
    ray_cfg = config.get("ray", {})
    raw_value = str(ray_cfg.get("dependency_strategy") or "").strip().lower()
    aliases = {
        "cluster": "cluster_preinstalled",
        "cluster_preinstalled": "cluster_preinstalled",
        "preinstalled": "cluster_preinstalled",
        "runtime": "runtime_env",
        "runtime_env": "runtime_env",
        "auto": "auto",
        "legacy": "auto",
    }
    normalized = aliases.get(raw_value, raw_value or "")
    if normalized == "cluster_preinstalled":
        return False
    return _uses_external_ray_cluster(config)


def _uses_remote_ray_client(config: Optional[Dict]) -> bool:
    if not isinstance(config, dict):
        return False
    ray_cfg = config.get("ray", {})
    address = str(ray_cfg.get("address") or "").strip()
    return address.startswith("ray://")


def _is_remote_ray_client_address(ray_address: Optional[str], config: Optional[Dict] = None) -> bool:
    normalized = str(ray_address or "").strip()
    if normalized.startswith("ray://"):
        return True
    return _uses_remote_ray_client(config)


def ensure_ray_client_runtime_env_pin_compatibility(
    ray_address: Optional[str] = None,
    config: Optional[Dict] = None,
) -> bool:
    """Work around Ray Client clusters whose specific server does not
    implement PinRuntimeEnvURI.

    On these clusters, any client-side runtime_env upload hangs or fails even
    though the package upload itself succeeds. Disabling the pin call keeps the
    runtime_env path usable for the lifetime of the current process.
    """
    global _RAY_CLIENT_RUNTIME_ENV_PIN_PATCHED
    if not _is_remote_ray_client_address(ray_address, config):
        return False
    if _RAY_CLIENT_RUNTIME_ENV_PIN_PATCHED:
        return True

    with _RAY_CLIENT_RUNTIME_ENV_PIN_PATCH_LOCK:
        if _RAY_CLIENT_RUNTIME_ENV_PIN_PATCHED:
            return True
        try:
            import ray.experimental.internal_kv as internal_kv
        except Exception:
            return False
        try:
            import ray.util.client.api as client_api
        except Exception:
            client_api = None
        try:
            import ray.util.client.worker as client_worker
        except Exception:
            client_worker = None

        noop_pin = lambda *args, **kwargs: None
        ray_packaging.pin_runtime_env_uri = noop_pin
        ray_packaging._pin_runtime_env_uri = noop_pin
        internal_kv._pin_runtime_env_uri = noop_pin
        if client_api is not None:
            client_api._ClientAPI._pin_runtime_env_uri = noop_pin
        if client_worker is not None:
            client_worker.Worker.pin_runtime_env_uri = noop_pin
        _RAY_CLIENT_RUNTIME_ENV_PIN_PATCHED = True
        return True


def _uses_external_ray_cluster(config: Optional[Dict]) -> bool:
    if not isinstance(config, dict):
        return False
    ray_cfg = config.get("ray", {})
    address = str(ray_cfg.get("address") or "").strip()
    return bool(address)


def _jobs_api_in_cluster_runtime(config: Optional[Dict]) -> bool:
    if not isinstance(config, dict):
        return False
    ray_cfg = config.get("ray", {})
    return bool(ray_cfg.get("jobs_api_in_cluster", False))


def _ray_dependency_strategy(config: Optional[Dict]) -> str:
    if not isinstance(config, dict):
        return "runtime_env"
    ray_cfg = config.get("ray", {})
    raw_value = str(ray_cfg.get("dependency_strategy") or "").strip().lower()
    aliases = {
        "cluster": "cluster_preinstalled",
        "cluster_preinstalled": "cluster_preinstalled",
        "preinstalled": "cluster_preinstalled",
        "runtime": "runtime_env",
        "runtime_env": "runtime_env",
        "auto": "auto",
        "legacy": "auto",
    }
    strategy = aliases.get(raw_value, raw_value or "auto")
    if strategy == "auto":
        ray_mode = str(ray_cfg.get("mode") or "").strip().lower()
        if _uses_external_ray_cluster(config) or ray_mode == "remote":
            return "cluster_preinstalled"
        return "runtime_env"
    if strategy not in {"cluster_preinstalled", "runtime_env"}:
        raise ValueError(
            "ray.dependency_strategy must be one of: auto, cluster_preinstalled, runtime_env"
        )
    return strategy


def _actor_inheritable_runtime_env(config: Optional[Dict]) -> Dict[str, Any]:
    runtime_env = copy.deepcopy(
        _configured_runtime_env(config, include_pip=_actor_runtime_env_should_include_pip(config))
    )
    runtime_env.pop("working_dir", None)

    py_modules = _filter_inheritable_py_modules(runtime_env.get("py_modules"))
    if py_modules:
        runtime_env["py_modules"] = py_modules
    else:
        runtime_env.pop("py_modules", None)

    if "excludes" in runtime_env and "py_modules" not in runtime_env:
        runtime_env.pop("excludes", None)

    return runtime_env


def _should_include_default_service_pip(config: Optional[Dict]) -> bool:
    if not isinstance(config, dict):
        return True
    if _ray_dependency_strategy(config) != "runtime_env":
        return False
    ray_cfg = config.get("ray", {})
    return bool(ray_cfg.get("include_default_service_pip", True))


def _should_auto_infer_required_pip(config: Optional[Dict]) -> bool:
    if not isinstance(config, dict):
        return True
    if _ray_dependency_strategy(config) != "runtime_env":
        return False
    ray_cfg = config.get("ray", {})
    return bool(ray_cfg.get("auto_required_pip", True))


def _configured_required_pip(config: Optional[Dict]) -> list[str]:
    if not isinstance(config, dict):
        return []

    ray_cfg = config.get("ray", {})
    packages: list[str] = []
    if _should_include_default_service_pip(config):
        packages.extend(_DEFAULT_SERVICE_PIP)

    if _should_auto_infer_required_pip(config):
        training_cfg = config.get("training", {}) if isinstance(config.get("training"), dict) else {}
        training_module = str(training_cfg.get("module") or "")
        training_name = str(training_cfg.get("name") or "")
        training_algorithm = str(training_cfg.get("algorithm") or "").upper()
        if (
            training_module == "src.impl.rllib_rl"
            or training_name == "RLlibRL"
            or training_algorithm in {"PPO", "DQN", "SAC"}
        ):
            packages.extend(_DEFAULT_RLLIB_PIP)

        env_cfg = config.get("environment", {}) if isinstance(config.get("environment"), dict) else {}
        env_module = str(env_cfg.get("module") or "")
        env_class = str(env_cfg.get("class") or env_cfg.get("name") or "")
        if env_module.startswith("src.envs.ob_gym") or "Orbital" in env_class or "Satellite" in env_class:
            packages.extend(_DEFAULT_ORBITAL_ENV_PIP)

    packages.extend(_dedupe_packages(ray_cfg.get("required_pip", [])))
    return _dedupe_packages(packages)


def _configured_runtime_env(config: Optional[Dict], *, include_pip: bool = True) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return {}

    ray_cfg = config.get("ray", {})
    runtime_env = _configured_runtime_env_spec(config)

    runtime_env["pip"] = _merge_dependency_spec(runtime_env.get("pip"), _configured_required_pip(config))
    runtime_env["pip"] = _merge_dependency_spec(runtime_env.get("pip"), ray_cfg.get("pip"))
    if runtime_env.get("pip") is None:
        runtime_env.pop("pip", None)

    if not include_pip:
        runtime_env.pop("pip", None)
        runtime_env.pop("conda", None)
        runtime_env.pop("uv", None)

    return runtime_env


def _runtime_env_source_config(config: Optional[Dict]) -> Optional[Dict]:
    if not isinstance(config, dict):
        return None
    prepared = config.get("__prepared_job_config__")
    if isinstance(prepared, dict):
        return copy.deepcopy(prepared)
    return copy.deepcopy(config)


def _ray_client_runtime_env_settings(config: Optional[Dict]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    ray_cfg = config.get("ray", {})
    settings = ray_cfg.get("client_runtime_env", {}) if isinstance(ray_cfg.get("client_runtime_env"), dict) else {}
    return copy.deepcopy(settings)


def _remote_connection_bundle_storage(config: Optional[Dict]) -> Optional[Dict[str, Any]]:
    if not isinstance(config, dict):
        return None

    settings = _ray_client_runtime_env_settings(config)
    if settings and not bool(settings.get("enabled", True)):
        return None

    storage_cfg = settings.get("storage") if isinstance(settings.get("storage"), dict) else None
    if storage_cfg is None and isinstance(config.get("artifact_storage"), dict):
        storage_cfg = copy.deepcopy(config.get("artifact_storage"))
    if not isinstance(storage_cfg, dict):
        return None

    backend = str(storage_cfg.get("backend") or "").strip().lower()
    if backend not in OBJECT_STORAGE_BACKENDS and backend not in _HTTP_FILE_SERVER_BACKENDS:
        return None
    # Ray 2.54.1 can still submit client-side runtime_env packages through the
    # native upload path once the PinRuntimeEnvURI gap is patched. Keep that as
    # the default for object-storage backends here because presigned object URLs
    # are not consistently accepted as connection-level `py_modules` entries.
    if backend in OBJECT_STORAGE_BACKENDS:
        return None
    return copy.deepcopy(storage_cfg)


def _remote_runtime_env_uri_cache_key(storage_cfg: Dict[str, Any], package_name: str) -> str:
    stable = {
        "backend": str(storage_cfg.get("backend") or "").strip().lower(),
        "bucket": str(storage_cfg.get("bucket") or "").strip(),
        "root_dir": str(storage_cfg.get("root_dir") or "").strip(),
        "endpoint_url": str(
            (storage_cfg.get("s3", {}) if isinstance(storage_cfg.get("s3"), dict) else {}).get("endpoint_url")
            or storage_cfg.get("endpoint_url")
            or ""
        ).strip(),
        "base_url": str(
            (storage_cfg.get("file_server", {}) if isinstance(storage_cfg.get("file_server"), dict) else {}).get("base_url")
            or storage_cfg.get("base_url")
            or ""
        ).strip(),
        "package_name": package_name,
    }
    return json.dumps(stable, sort_keys=True, ensure_ascii=False)


def _cached_remote_runtime_env_uri(cache_key: str) -> Optional[str]:
    with _REMOTE_RUNTIME_ENV_URI_CACHE_LOCK:
        cached = _REMOTE_RUNTIME_ENV_URI_CACHE.get(cache_key)
        if not isinstance(cached, dict):
            return None
        expires_at = float(cached.get("expires_at", 0) or 0)
        if expires_at and expires_at <= time.time() + 60:
            _REMOTE_RUNTIME_ENV_URI_CACHE.pop(cache_key, None)
            return None
        uri = str(cached.get("uri") or "").strip()
        return uri or None


def _store_remote_runtime_env_uri(cache_key: str, uri: str, *, expires_at: float = 0.0) -> str:
    with _REMOTE_RUNTIME_ENV_URI_CACHE_LOCK:
        _REMOTE_RUNTIME_ENV_URI_CACHE[cache_key] = {
            "uri": str(uri),
            "expires_at": float(expires_at or 0.0),
        }
    return str(uri)


def _local_runtime_env_archive(
    source_path: Path,
    *,
    package_name: str,
    excludes: Optional[list[str]] = None,
) -> Path:
    _RUNTIME_ENV_BUNDLE_CACHE.mkdir(parents=True, exist_ok=True)
    archive_path = _RUNTIME_ENV_BUNDLE_CACHE / package_name
    if archive_path.exists():
        return archive_path

    if source_path.is_file() and source_path.suffix.lower() in {".zip", ".whl"}:
        return source_path

    ray_packaging.create_package(
        source_path.as_posix(),
        archive_path,
        include_gitignore=True,
        excludes=list(excludes or []),
        logger=None,
    )
    return archive_path


def _connection_runtime_env_needs_remote_publish(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    if text.startswith("file://"):
        return True
    return not _is_remote_runtime_env_uri(text)


def _resolve_publishable_runtime_env_path(path: Any) -> Path:
    text = str(path or "").strip()
    if text.startswith("file://"):
        parsed = urllib.parse.urlparse(text)
        return Path(urllib.request.url2pathname(parsed.path)).expanduser().resolve()
    return Path(text).expanduser().resolve()


def _upload_runtime_env_archive(archive_path: Path, *, package_name: str, storage_cfg: Dict[str, Any]) -> str:
    backend = str(storage_cfg.get("backend") or "").strip().lower()
    cache_key = _remote_runtime_env_uri_cache_key(storage_cfg, package_name)
    cached = _cached_remote_runtime_env_uri(cache_key)
    if cached:
        return cached

    if backend in OBJECT_STORAGE_BACKENDS:
        bucket = str(storage_cfg.get("bucket") or "").strip()
        if not bucket:
            raise ValueError("ray.client_runtime_env.storage.bucket is required for object storage backends")
        root_dir = str(storage_cfg.get("root_dir") or "").strip()
        remote_key = join_object_key(root_dir, _REMOTE_RUNTIME_ENV_BUNDLE_SUBDIR, package_name)
        client = ObjectStorageClient.from_storage_config(storage_cfg)
        client.upload_file(archive_path, bucket, remote_key)
        try:
            expires_in = client.presign_expiration_s
            uri = client.presign_get_url(bucket, remote_key, expires_in=expires_in)
            return _store_remote_runtime_env_uri(cache_key, uri, expires_at=time.time() + expires_in)
        except Exception:
            uri = f"s3://{bucket}/{remote_key}"
            return _store_remote_runtime_env_uri(cache_key, uri)

    if backend in _HTTP_FILE_SERVER_BACKENDS:
        file_server_cfg = storage_cfg.get("file_server", {}) if isinstance(storage_cfg.get("file_server"), dict) else {}
        base_url = file_server_cfg.get("base_url") or storage_cfg.get("base_url")
        if not base_url:
            raise ValueError("ray.client_runtime_env.storage.file_server.base_url is required for http_file_server")
        root_dir = normalize_remote_path(storage_cfg.get("root_dir") or ".")
        remote_path = join_remote_path(root_dir, _REMOTE_RUNTIME_ENV_BUNDLE_SUBDIR, package_name)
        client = HTTPFileStorageClient(base_url)
        client.upload_file(archive_path, remote_path)
        return _store_remote_runtime_env_uri(cache_key, client.build_download_url(remote_path))

    raise ValueError(f"unsupported ray.client_runtime_env.storage backend: {backend}")


def _publish_runtime_env_local_path(path: Any, *, storage_cfg: Dict[str, Any]) -> str:
    text = str(path or "").strip()
    if not text or not _connection_runtime_env_needs_remote_publish(text):
        return text

    resolved = _resolve_publishable_runtime_env_path(text)
    if not resolved.exists():
        return resolved.as_posix()

    excludes = _runtime_env_packaging_excludes(resolved.as_posix())
    if resolved.is_dir():
        package_uri = ray_packaging.get_uri_for_directory(
            resolved.as_posix(),
            include_gitignore=True,
            excludes=excludes,
        )
    elif resolved.is_file() and resolved.suffix.lower() in {".zip", ".whl"}:
        package_uri = ray_packaging.get_uri_for_package(resolved)
    else:
        package_uri = ray_packaging.get_uri_for_file(resolved.as_posix())
    package_name = str(package_uri).split("://", 1)[-1]
    archive_path = _local_runtime_env_archive(resolved, package_name=package_name, excludes=excludes)
    return _upload_runtime_env_archive(archive_path, package_name=package_name, storage_cfg=storage_cfg)


def _remoteize_connection_runtime_env(runtime_env: Dict[str, Any], config: Optional[Dict]) -> Dict[str, Any]:
    storage_cfg = _remote_connection_bundle_storage(config)
    if storage_cfg is None:
        return runtime_env

    remoteized = copy.deepcopy(runtime_env)
    py_modules: list[str] = []
    changed = False

    working_dir = str(remoteized.pop("working_dir", "") or "").strip()
    if working_dir:
        bundle_uri = (
            _publish_runtime_env_local_path(working_dir, storage_cfg=storage_cfg)
            if _connection_runtime_env_needs_remote_publish(working_dir)
            else working_dir
        )
        if bundle_uri:
            py_modules.append(bundle_uri)
            changed = True

    for item in _dedupe_list(remoteized.get("py_modules")):
        text = str(item or "").strip()
        if not text:
            continue
        if not _connection_runtime_env_needs_remote_publish(text):
            py_modules.append(text)
            continue
        py_modules.append(_publish_runtime_env_local_path(text, storage_cfg=storage_cfg))
        changed = True
    if py_modules:
        remoteized["py_modules"] = py_modules
    elif changed:
        remoteized.pop("py_modules", None)

    return remoteized


def _package_local_runtime_env_path(path: Any, *, excludes: Optional[list[str]] = None) -> str:
    text = str(path or "").strip()
    if not text or _is_remote_runtime_env_uri(text):
        return text

    resolved = Path(text).expanduser().resolve()
    if not resolved.exists() or not ray.is_initialized():
        return resolved.as_posix()

    ensure_ray_client_runtime_env_pin_compatibility()
    _RUNTIME_ENV_PACKAGE_CACHE.mkdir(parents=True, exist_ok=True)
    packaging_excludes = list(excludes or [])
    if resolved.is_dir():
        pkg_uri = ray_packaging.get_uri_for_directory(
            resolved.as_posix(),
            include_gitignore=True,
            excludes=packaging_excludes,
        )
        ray_packaging.upload_package_if_needed(
            pkg_uri,
            _RUNTIME_ENV_PACKAGE_CACHE.as_posix(),
            resolved.as_posix(),
            include_gitignore=True,
            excludes=packaging_excludes,
        )
        return pkg_uri

    pkg_uri = ray_packaging.get_uri_for_package(resolved)
    ray_packaging.upload_package_if_needed(
        pkg_uri,
        _RUNTIME_ENV_PACKAGE_CACHE.as_posix(),
        resolved.as_posix(),
        include_gitignore=True,
    )
    return pkg_uri


def _runtime_env_packaging_excludes(path: Any) -> list[str]:
    text = str(path or "").strip()
    if not text:
        return []
    try:
        resolved = Path(text).expanduser().resolve()
    except Exception:
        return []
    if resolved == PROJECT_ROOT.resolve():
        return list(_DEFAULT_RUNTIME_ENV_EXCLUDES)
    return []


def _package_runtime_env_local_paths(runtime_env: Dict[str, Any]) -> Dict[str, Any]:
    packaged = copy.deepcopy(runtime_env)

    working_dir = str(packaged.get("working_dir") or "").strip()
    if working_dir:
        packaged["working_dir"] = _package_local_runtime_env_path(
            working_dir,
            excludes=_runtime_env_packaging_excludes(working_dir),
        )

    py_modules = []
    for item in _dedupe_list(packaged.get("py_modules")):
        text = str(item or "").strip()
        if not text:
            continue
        py_modules.append(
            _package_local_runtime_env_path(
                text,
                excludes=_runtime_env_packaging_excludes(text),
            )
        )
    if py_modules:
        packaged["py_modules"] = py_modules
    else:
        packaged.pop("py_modules", None)

    return packaged


def build_runtime_env(config: Optional[Dict] = None, *, include_pip: bool = True) -> dict:
    source_config = _runtime_env_source_config(config)
    runtime_env: Dict[str, Any] = _base_connection_runtime_env()
    if not source_config:
        return _merge_runtime_env_dicts(runtime_env, _project_code_runtime_env(config))

    runtime_env = _merge_runtime_env_dicts(runtime_env, _project_code_runtime_env(source_config))
    runtime_env = _merge_runtime_env_dicts(runtime_env, build_remote_runtime_env(source_config))
    runtime_env = _merge_runtime_env_dicts(
        runtime_env,
        _configured_runtime_env(source_config, include_pip=include_pip),
    )
    return runtime_env


def build_connection_runtime_env(config: Optional[Dict] = None, *, include_pip: bool = True) -> dict:
    runtime_env = build_runtime_env(config, include_pip=include_pip)
    if not _uses_remote_ray_client(config):
        return runtime_env
    return _remoteize_connection_runtime_env(runtime_env, config)


def build_packaged_actor_runtime_env(config: Optional[Dict] = None, *, include_pip: bool = False) -> dict:
    source_config = _runtime_env_source_config(config)
    if not isinstance(source_config, dict):
        return {}

    runtime_env = build_actor_runtime_env(source_config)
    packaged_source_env = _package_runtime_env_local_paths(
        build_runtime_env(source_config, include_pip=include_pip)
    )

    working_dir = str(packaged_source_env.get("working_dir") or "").strip()
    if working_dir:
        runtime_env["working_dir"] = working_dir

    py_modules = []
    for item in _dedupe_list(packaged_source_env.get("py_modules")):
        text = str(item or "").strip()
        if not text:
            continue
        py_modules.append(text)
    if py_modules:
        runtime_env["py_modules"] = _dedupe_list(runtime_env.get("py_modules", [])) + [
            item
            for item in py_modules
            if item not in _dedupe_list(runtime_env.get("py_modules", []))
        ]

    return runtime_env


def build_execution_runtime_env(config: Optional[Dict] = None) -> dict:
    return build_runtime_env(config, include_pip=True)


def build_task_runtime_env(config: Optional[Dict] = None) -> dict:
    if not isinstance(config, dict):
        return {}

    runtime_env: Dict[str, Any] = _actor_inheritable_runtime_env(config)
    task_runtime_env = build_actor_runtime_env(config)
    runtime_env = _merge_runtime_env_dicts(runtime_env, task_runtime_env)
    return runtime_env


def build_actor_runtime_env(config: Optional[Dict] = None) -> dict:
    if not isinstance(config, dict):
        return {}

    runtime_env: Dict[str, Any] = _actor_inheritable_runtime_env(config)

    workspaces = config.get("runtime_extensions", {}).get("workspaces", []) or []
    py_modules = []
    for workspace in workspaces:
        if not isinstance(workspace, dict):
            continue
        uri = workspace.get("uri") or workspace.get("path")
        workspace_format = str(workspace.get("format", "auto")).strip().lower()
        if not _is_supported_remote_py_module_uri(uri):
            continue
        workspace_runtime_env = workspace.get("runtime_env", {}) if isinstance(workspace.get("runtime_env"), dict) else {}
        if bool(workspace_runtime_env.get("working_dir", False)):
            continue
        if workspace_format in {"http_directory", "file_server_directory"}:
            continue
        if isinstance(uri, str) and uri.startswith("http://"):
            continue
        if bool(workspace_runtime_env.get("py_modules", True)):
            py_modules.append(uri)

    if py_modules:
        runtime_env = _merge_runtime_env_dicts(runtime_env, {"py_modules": py_modules})
    return runtime_env


def build_manager_actor_runtime_env(
    config: Optional[Dict] = None,
    *,
    ray_address: Optional[str] = None,
) -> dict:
    _ = ray_address
    source_config = _runtime_env_source_config(config)
    if not isinstance(source_config, dict):
        # Service warmup can create the detached manager before any concrete
        # job config exists. Package the project code anyway so the remote
        # manager actor can import `src.*`.
        return _package_runtime_env_local_paths(build_runtime_env(None, include_pip=False))
    include_pip = _actor_runtime_env_should_include_pip(source_config)
    return build_packaged_actor_runtime_env(source_config, include_pip=include_pip)


def _runtime_env_signature(config: Optional[Dict], *, include_pip: bool) -> str:
    return json.dumps(build_connection_runtime_env(config, include_pip=include_pip), sort_keys=True, default=str)


def init_ray_connect(
    ray_address: Optional[str],
    config: Optional[Dict] = None,
    *,
    allow_multiple: bool = False,
):
    global _CURRENT_RUNTIME_ENV_SIGNATURE
    _configure_remote_ray_client_process_env(ray_address, config)
    ensure_ray_client_runtime_env_pin_compatibility(ray_address=ray_address, config=config)
    normalized_address = ray_address or None
    current_address = _current_gcs_address()

    if ray.is_initialized() and normalized_address is None:
        # Local direct mode should keep using the current Python process
        # environment instead of tearing down/rebuilding Ray from request
        # threads whenever config details change.
        return

    # Keep the top-level Ray connection environment lightweight. Dependency
    # installation is delegated to managed actors/tasks when needed, while local
    # direct mode uses the current Python environment instead of rebuilding it
    # through runtime_env pip.
    include_pip = False
    if normalized_address and (_skip_runtime_env_on_connect() or _jobs_api_in_cluster_runtime(config)):
        desired_signature = "__skip_runtime_env_on_connect__"
        runtime_env = {}
    else:
        desired_signature = _runtime_env_signature(config, include_pip=include_pip)
        runtime_env = build_connection_runtime_env(config, include_pip=include_pip)

    if normalized_address and allow_multiple:
        init_kwargs = {
            "ignore_reinit_error": True,
            "runtime_env": runtime_env,
            "log_to_driver": False,
            "allow_multiple": True,
        }
        return ray.init(address=normalized_address, **init_kwargs)

    if ray.is_initialized():
        if normalized_address is None and _CURRENT_RUNTIME_ENV_SIGNATURE == desired_signature:
            return
        if (
            normalized_address
            and current_address
            and normalized_address.replace("ray://", "").split(":")[0] in current_address
            and _CURRENT_RUNTIME_ENV_SIGNATURE == desired_signature
        ):
            return
        ray.shutdown()

    if normalized_address:
        init_kwargs = {
            "ignore_reinit_error": True,
            "runtime_env": runtime_env,
            "log_to_driver": False,
        }
        result = ray.init(address=normalized_address, **init_kwargs)
    else:
        local_init_kwargs = {
            "address": "local",
            "ignore_reinit_error": True,
            "log_to_driver": False,
            "include_dashboard": False,
        }
        try:
            result = ray.init(**local_init_kwargs)
        except Exception as exc:
            message = str(exc)
            if "timed out during startup" not in message:
                raise
            try:
                ray.shutdown()
            except Exception:
                pass
            time.sleep(1.0)
            result = ray.init(**local_init_kwargs)
    _CURRENT_RUNTIME_ENV_SIGNATURE = desired_signature
    return result


def close_ray():
    global _CURRENT_RUNTIME_ENV_SIGNATURE
    if not ray.is_initialized():
        return False
    ray.shutdown()
    _CURRENT_RUNTIME_ENV_SIGNATURE = None
    return True
