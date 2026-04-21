import ast
import copy
import importlib
import inspect
import json
import os
import subprocess
import sys
import threading
import uuid
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import ray
from fastapi.encoders import jsonable_encoder
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import src.ray_manager as rm
from src.config_runtime import deep_merge_dicts
from src.engine.auto_config import AnyModule
from src.config_templates import (
    build_template_ui_schema,
    describe_config_template,
    list_config_templates,
)
from src.evaluation_data_service import (
    export_evaluation_query_csv,
    get_evaluation_data_detail,
    query_evaluation_data,
)
from src.file_browser import browse_path, list_nfs_mounts, mount_nfs_share, unmount_nfs_share
from src.service import get_job_service_client
from src.service.ray_job_manager import delete_manager_actor
from src.service.ray_job_manager import uses_ray_jobs_api_backend
from src.application.services.result_view_service import filter_job_result_payload
from src.application.services.step_trace_service import (
    iter_step_trace_lines,
    materialize_step_trace_source,
    read_step_trace_records,
    result_step_trace_path,
)


app = FastAPI(
    title="RayRL Service API",
    description="持续运行的 RayRL 服务，负责提交和管理远程 Ray 任务。",
    version="0.2.0",
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


_STARTUP_STATE: Dict[str, Any] = {
    "manager_cleanup": {"enabled": False},
    "ray_warmup": {"enabled": False},
}

_JOB_CLIENT_CACHE: Dict[str, Any] = {}
_JOB_CLIENT_CACHE_LOCK = threading.Lock()
_LAST_KNOWN_RAY_ADDRESS: Optional[str] = None
_PROJECT_EXECUTION_SERVICE: Optional[Any] = None


def _project_execution_service():
    global _PROJECT_EXECUTION_SERVICE
    if _PROJECT_EXECUTION_SERVICE is None:
        from src.application.services.execution_service import ExecutionService

        _PROJECT_EXECUTION_SERVICE = ExecutionService()
    return _PROJECT_EXECUTION_SERVICE


def _project_backend_config(project_dir: str) -> Optional[Dict[str, Any]]:
    service = _project_execution_service()
    loader = getattr(service, "_job_backend_config", None)
    if not callable(loader):
        return None
    try:
        config = loader(project_dir)
    except Exception:
        return None
    return copy.deepcopy(config) if isinstance(config, dict) else None


def _service_project_dir() -> Optional[str]:
    project_dir = str(os.environ.get("RAYEXP_PROJECT_DIR") or "").strip()
    if not project_dir:
        return None
    try:
        from src.application.services.project_service import ProjectService

        return ProjectService().find_project_root(project_dir).as_posix()
    except Exception:
        return None


def _request_project_dir(payload: Optional[Dict[str, Any]] = None) -> Optional[str]:
    if isinstance(payload, dict):
        project_dir = str(payload.get("project_dir", payload.get("projectDir")) or "").strip()
        if project_dir:
            return project_dir
    return _service_project_dir()


@contextmanager
def _project_import_context(project_dir: str):
    from src.application.services.project_service import ProjectService

    project_root = Path(ProjectService().find_project_root(project_dir)).resolve()
    candidate_paths = [project_root, project_root / "src"]
    added_paths: List[str] = []
    for candidate in candidate_paths:
        if not candidate.exists():
            continue
        candidate_text = candidate.as_posix()
        if candidate_text in sys.path:
            continue
        sys.path.insert(0, candidate_text)
        added_paths.append(candidate_text)
    importlib.invalidate_caches()
    try:
        yield project_root.as_posix()
    finally:
        for candidate_text in reversed(added_paths):
            try:
                sys.path.remove(candidate_text)
            except ValueError:
                pass


def _normalize_project_function_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    project_dir = _request_project_dir(payload)
    module = payload.get("module")
    function_name = (
        payload.get("name")
        or payload.get("class")
        or payload.get("class_name")
        or payload.get("className")
        or payload.get("method")
        or payload.get("method_name")
        or payload.get("methodName")
    )
    kwargs = payload.get("kwargs", {})
    if not project_dir:
        raise ValueError("'project_dir' is required")
    module_text = str(module or "").strip()
    function_text = str(function_name or "").strip()
    if not module_text:
        raise ValueError("'module' is required")
    if not function_text:
        raise ValueError("one of 'name', 'class', or 'method' is required")
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise ValueError("'kwargs' must be a JSON object when provided")
    return {
        "project_dir": project_dir,
        "module": module_text,
        "function_name": function_text,
        "kwargs": copy.deepcopy(kwargs),
    }


def _call_project_function(project_dir: str, module: str, function_name: str, kwargs: Dict[str, Any]) -> Any:
    with _project_import_context(project_dir) as effective_project_dir:
        target = AnyModule({"module": module, "name": function_name})
        target_callable = getattr(target, "target", None)
        if inspect.iscoroutinefunction(target_callable):
            raise TypeError("async project functions are not supported by this endpoint")
        result = target(**copy.deepcopy(kwargs))
        if inspect.isawaitable(result):
            raise TypeError("async project functions are not supported by this endpoint")
        return {
            "project_dir": effective_project_dir,
            "module": module,
            "name": function_name,
            "kwargs": copy.deepcopy(kwargs),
            "result": jsonable_encoder(result),
        }


def _merge_project_backend_defaults(
    config: Optional[Dict[str, Any]],
    *,
    project_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if config is None:
        merged_config: Optional[Dict[str, Any]] = {}
    elif isinstance(config, dict):
        merged_config = copy.deepcopy(config)
    else:
        return copy.deepcopy(config)

    effective_project_dir = str(project_dir or "").strip() or _service_project_dir()
    if not effective_project_dir:
        return merged_config
    backend_config = _project_backend_config(effective_project_dir)
    if not isinstance(backend_config, dict):
        return merged_config

    if merged_config is None:
        merged_config = {}
    for key in ("ray", "python", "job_store", "artifact_storage"):
        project_value = backend_config.get(key)
        request_value = merged_config.get(key)
        if isinstance(project_value, dict) and isinstance(request_value, dict):
            merged_config[key] = deep_merge_dicts(copy.deepcopy(project_value), request_value)
        elif isinstance(project_value, dict) and key not in merged_config:
            merged_config[key] = copy.deepcopy(project_value)
    return merged_config


def _project_job_client(project_dir: str):
    project_dir_text = str(project_dir or "").strip()
    if not project_dir_text:
        raise ValueError("project_dir is required")
    backend_config = _project_backend_config(project_dir_text)
    ray_cfg = backend_config.get("ray") if isinstance(backend_config, dict) else {}
    ray_address = str(ray_cfg.get("address") or "").strip() if isinstance(ray_cfg, dict) else ""
    ray_mode = str(ray_cfg.get("mode", "remote")).strip().lower() if isinstance(ray_cfg, dict) else "remote"
    if not ray_address and ray_mode == "local" and not ray.is_initialized():
        rm.init_ray_connect(ray_address=None, config=None)
    return _job_client(backend_config)


def _prepare_runtime_config_lazy(config: Dict[str, Any]) -> Dict[str, Any]:
    from src.application.services.raw_config_service import prepare_runtime_config

    return prepare_runtime_config(config)


def _run_config_lazy(config: Dict[str, Any]) -> Dict[str, Any]:
    from src.application.services.raw_config_service import run_config

    return run_config(config)

_KNOWN_CONFIG_TREE: Dict[str, Any] = {
    "task": True,
    "job_id": True,
    "model_path": True,
    "evaluate_after_training": True,
    "simulation": True,
    "ray": {
        "address": True,
        "mode": True,
        "namespace": True,
        "dashboard_url": True,
        "jobs_api_url": True,
        "dashboard_host": True,
        "dashboard_port": True,
        "use_jobs_api": True,
        "job_submission_backend": True,
        "submission_backend": True,
        "local": True,
        "client_runtime_env": True,
        "remote": {
            "num_cpus_per_task": True,
            "num_gpus_per_task": True,
            "actor_gpu_policy": True,
            "pin_actor_to_gpu_node_when_inner_gpu_used": True,
            "gpu_node_resource_key": True,
            "gpu_node_resource_amount": True,
        },
        "runtime_env": True,
        "required_pip": True,
        "pip": True,
        "include_default_service_pip": True,
        "auto_required_pip": True,
    },
    "artifact_storage": True,
    "training": {
        "module": True,
        "name": True,
        "class": True,
        "algorithm": True,
        "framework": True,
        "policy": True,
        "total_timesteps": True,
        "n_envs": True,
        "num_envs": True,
        "n_steps": True,
        "batch_size": True,
        "n_epochs": True,
        "checkpoint_dir": True,
        "tensorboard_log": True,
        "n_eval_episodes": True,
        "model_path": True,
        "rllib": True,
    },
    "environment": {
        "environment": True,
        "simulation": True,
        "simulation_ref": True,
        "module": True,
        "class": True,
        "name": True,
        "multi_agent_env": True,
        "training_agent_key": True,
        "use_compute_graph_proxy": True,
        "simulation_backend": True,
        "adapter": True,
        "wrappers": True,
        "agents": True,
        "max_episode_steps": True,
        "random_seed": True,
        "initial_state_mode": True,
        "dt": True,
        "R_cap": True,
        "n": True,
        "have_sun": True,
        "have_fuel_constraint": True,
        "sun_visibility_angle": True,
        "sun_phase": True,
        "reference_orbit_radius": True,
        "propagation_backend": True,
        "propagation_workers": True,
        "propagation_ray_remote_args": True,
        "num_red": True,
        "num_blue": True,
        "red_names": True,
        "blue_names": True,
        "reward_scale": True,
        "red_reward_threshold": True,
        "red_team_weight": True,
        "red_personal_weight": True,
        "red_satellite": True,
        "blue_satellite": True,
        "satellite_configs": True,
        "orbital_config": True,
    },
    "evaluation": {
        "num_episodes": True,
        "output_dir": True,
    },
    "run": {
        "max_steps": True,
        "frame_buffer_size": True,
        "deterministic": True,
    },
    "service": {
        "disable_train_runtime_env": True,
        "iteration_sleep_seconds": True,
        "test_actor_start_delay_seconds": True,
        "actor_start_timeout_seconds": True,
        "log_stage": True,
        "task_handlers": True,
        "managed_job_handlers": True,
        "task_options": True,
    },
    "job_store": {
        "enabled": True,
        "backend": True,
        "bucket": True,
        "root_dir": True,
        "local_cache_dir": True,
        "s3": True,
        "index": {
            "root_dir": True,
            "shard_count": True,
            "authoritative": True,
        },
    },
    "logging": True,
    "redis": {
        "enabled": True,
        "url": True,
        "stream_key": True,
        "job_stream_key": True,
        "maxlen": True,
    },
    "storage": True,
    "config_processors": True,
    "runtime_extensions": True,
}


def _env_flag(name: str, default: bool = False) -> bool:
    value = str(os.environ.get(name, "")).strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "y", "on"}


def _stream_gzip_bytes(chunks: Any) -> Any:
    compressor = zlib.compressobj(wbits=31)
    for chunk in chunks:
        if not chunk:
            continue
        compressed = compressor.compress(chunk)
        if compressed:
            yield compressed
    tail = compressor.flush()
    if tail:
        yield tail


def _job_client_cache_key(ray_address: Optional[str]) -> str:
    return str(ray_address or "__local__")


def _job_client_request_cache_key(ray_address: Optional[str]) -> str:
    base_key = _job_client_cache_key(ray_address)
    if ray_address and threading.current_thread() is not threading.main_thread():
        return f"{base_key}::thread:{threading.get_ident()}"
    return base_key


def _default_ray_address() -> Optional[str]:
    value = os.environ.get("RAYRL_WARMUP_RAY_ADDRESS") or os.environ.get("RAY_ADDRESS")
    normalized = str(value or "").strip()
    return normalized or None


def _remember_ray_address(ray_address: Optional[str]) -> None:
    global _LAST_KNOWN_RAY_ADDRESS
    normalized = str(ray_address or "").strip()
    if normalized:
        _LAST_KNOWN_RAY_ADDRESS = normalized


def _effective_ray_address(config: Optional[Dict[str, Any]] = None) -> Optional[str]:
    if isinstance(config, dict):
        explicit = str(config.get("ray", {}).get("address") or "").strip()
        if explicit:
            _remember_ray_address(explicit)
            return explicit

    default_address = _default_ray_address()
    if default_address:
        _remember_ray_address(default_address)
        return default_address

    if _LAST_KNOWN_RAY_ADDRESS:
        return _LAST_KNOWN_RAY_ADDRESS

    return None


def _manager_runtime_env_signature(config: Optional[Dict[str, Any]]) -> str:
    if not isinstance(config, dict):
        return ""
    return json.dumps(rm.build_connection_runtime_env(config, include_pip=False), sort_keys=True, default=str)


def _manager_client_config_signature(config: Optional[Dict[str, Any]]) -> str:
    if not isinstance(config, dict):
        return ""
    payload: Dict[str, Any] = {}
    for key in ("artifact_storage", "job_store", "redis", "service", "python"):
        value = config.get(key)
        if isinstance(value, dict) and value:
            payload[key] = copy.deepcopy(value)
    if not payload:
        return ""
    return json.dumps(payload, sort_keys=True, default=str)


def _job_client_cache_entry_parts(entry: Any) -> tuple[Any, str, str]:
    if isinstance(entry, dict) and "client" in entry:
        return (
            entry.get("client"),
            str(entry.get("manager_runtime_env_signature") or ""),
            str(entry.get("manager_config_signature") or ""),
        )
    return entry, "", ""


def _store_job_client_cache_entry(
    cache_key: str,
    client: Any,
    manager_runtime_env_signature: str,
    manager_config_signature: str,
) -> None:
    _JOB_CLIENT_CACHE[cache_key] = {
        "client": client,
        "manager_runtime_env_signature": manager_runtime_env_signature,
        "manager_config_signature": manager_config_signature,
    }


def _evict_job_client_cache_entry(ray_address: Optional[str]) -> None:
    with _JOB_CLIENT_CACHE_LOCK:
        base_key = _job_client_cache_key(ray_address)
        keys_to_delete = [key for key in _JOB_CLIENT_CACHE if key == base_key or str(key).startswith(f"{base_key}::thread:")]
        for key in keys_to_delete:
            client, _, _ = _job_client_cache_entry_parts(_JOB_CLIENT_CACHE.pop(key, None))
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def _validate_job_client(client: Any) -> None:
    warmup = getattr(client, "warmup", None)
    if callable(warmup):
        warmup()
        return
    summarize = getattr(client, "summarize_jobs", None)
    if callable(summarize):
            summarize()


def _client_uses_detached_manager(client: Any) -> bool:
    return bool(getattr(client, "uses_detached_manager", True))


def _startup_ready() -> bool:
    warmup = _STARTUP_STATE.get("ray_warmup", {})
    if not isinstance(warmup, dict):
        return True
    if not bool(warmup.get("enabled", False)):
        return True
    return bool(warmup.get("succeeded", False))


@app.on_event("startup")
def cleanup_detached_manager_on_startup() -> None:
    if not _env_flag("RAYRL_RESET_MANAGER_ON_START", False):
        return

    ray_address = os.environ.get("RAYRL_RESET_MANAGER_RAY_ADDRESS") or os.environ.get("RAY_ADDRESS")
    _STARTUP_STATE["manager_cleanup"] = {
        "enabled": True,
        "ray_address": ray_address or None,
        "succeeded": False,
    }
    try:
        result = delete_manager_actor(ray_address=ray_address or None)
        _STARTUP_STATE["manager_cleanup"] = {
            "enabled": True,
            "ray_address": ray_address or None,
            "succeeded": True,
            "result": result,
        }
        print(
            "[rayrl] startup manager cleanup:",
            json.dumps(
                {
                    **result,
                    "ray_address": ray_address or None,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    except Exception as exc:
        _STARTUP_STATE["manager_cleanup"] = {
            "enabled": True,
            "ray_address": ray_address or None,
            "succeeded": False,
            "error": str(exc),
        }
        print(
            "[rayrl] startup manager cleanup failed:",
            json.dumps(
                {
                    "ray_address": ray_address or None,
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


@app.on_event("startup")
def warmup_ray_job_client_on_startup() -> None:
    if not _env_flag("RAYRL_WARMUP_ON_START", True):
        _STARTUP_STATE["ray_warmup"] = {"enabled": False}
        return

    ray_address = _default_ray_address()
    if not ray_address:
        _STARTUP_STATE["ray_warmup"] = {
            "enabled": False,
            "skipped": True,
            "reason": "no default ray address configured",
        }
        return

    _STARTUP_STATE["ray_warmup"] = {
        "enabled": True,
        "ray_address": ray_address or None,
        "succeeded": False,
        "pending": True,
    }

    def _warmup_task() -> None:
        try:
            cache_key = _job_client_cache_key(ray_address or None)
            with _JOB_CLIENT_CACHE_LOCK:
                _JOB_CLIENT_CACHE.pop(cache_key, None)
                client = get_job_service_client(ray_address=ray_address or None, config=None)
                _store_job_client_cache_entry(cache_key, client, "", "")
            try:
                _validate_job_client(client)
            except Exception:
                if _client_uses_detached_manager(client):
                    delete_manager_actor(ray_address=ray_address or None, config=None)
                with _JOB_CLIENT_CACHE_LOCK:
                    _JOB_CLIENT_CACHE.pop(cache_key, None)
                    client = get_job_service_client(ray_address=ray_address or None, config=None)
                    _store_job_client_cache_entry(cache_key, client, "", "")
                _validate_job_client(client)
            _STARTUP_STATE["ray_warmup"] = {
                "enabled": True,
                "ray_address": ray_address or None,
                "succeeded": True,
                "pending": False,
                "message": (
                    "ray connection and detached manager are ready"
                    if _client_uses_detached_manager(client)
                    else "ray jobs api client is ready"
                ),
            }
            print(
                "[rayrl] startup ray warmup:",
                json.dumps(_STARTUP_STATE["ray_warmup"], ensure_ascii=False),
                flush=True,
            )
        except Exception as exc:
            _STARTUP_STATE["ray_warmup"] = {
                "enabled": True,
                "ray_address": ray_address or None,
                "succeeded": False,
                "pending": False,
                "error": str(exc),
            }
            print(
                "[rayrl] startup ray warmup failed:",
                json.dumps(_STARTUP_STATE["ray_warmup"], ensure_ascii=False),
                flush=True,
            )

    if _env_flag("RAYRL_WARMUP_BACKGROUND", False):
        threading.Thread(target=_warmup_task, name="rayrl-startup-warmup", daemon=True).start()
        return
    _warmup_task()


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        if isinstance(exc.detail, dict) and exc.detail.get("type") not in {None, "route_not_found"}:
            return JSONResponse(status_code=404, content={"detail": exc.detail})
        return JSONResponse(
            status_code=404,
            content={
                "detail": {
                    "type": "route_not_found",
                    "message": f"route not found: {request.method} {request.url.path}",
                    "hint": "Confirm the URL path is correct and restart the HTTP service if new endpoints were just added.",
                }
            },
        )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


def _normalize_request_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")

    if "config" not in payload:
        return copy.deepcopy(payload)

    return _normalize_embedded_config(payload["config"])


def _normalize_project_experiment_request(payload: Dict[str, Any]) -> Dict[str, str]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    project_dir = payload.get("project_dir", payload.get("projectDir"))
    experiment_ref = payload.get("experiment_ref", payload.get("experimentRef", payload.get("experiment")))
    project_dir_text = str(project_dir or "").strip()
    experiment_ref_text = str(experiment_ref or "").strip()
    if not project_dir_text:
        raise ValueError("'project_dir' is required")
    if not experiment_ref_text:
        raise ValueError("'experiment_ref' is required")
    return {
        "project_dir": project_dir_text,
        "experiment_ref": experiment_ref_text,
    }


def _normalize_project_plan_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    project_dir = payload.get("project_dir", payload.get("projectDir"))
    plan_ref = payload.get("plan_ref", payload.get("planRef", payload.get("plan")))
    inline_plan = payload.get("plan_document", payload.get("planDocument"))
    raw_inputs = payload.get("inputs")
    if inline_plan is None and isinstance(payload.get("plan"), dict):
        inline_plan = payload.get("plan")
        if isinstance(plan_ref, dict):
            plan_ref = None
    project_dir_text = str(project_dir or "").strip()
    plan_ref_text = str(plan_ref or "").strip()
    if not project_dir_text:
        raise ValueError("'project_dir' is required")
    if not plan_ref_text and not isinstance(inline_plan, dict):
        raise ValueError("either 'plan_ref' or inline 'plan' is required")
    if raw_inputs is None:
        inputs = None
    elif isinstance(raw_inputs, dict):
        inputs = copy.deepcopy(raw_inputs)
    else:
        raise ValueError("'inputs' must be a JSON object when provided")
    return {
        "project_dir": project_dir_text,
        "plan_ref": plan_ref_text or None,
        "plan": copy.deepcopy(inline_plan) if isinstance(inline_plan, dict) else None,
        "inputs": inputs,
    }


def _is_project_experiment_payload(payload: Dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    if "config" in payload:
        return False
    project_dir = payload.get("project_dir", payload.get("projectDir"))
    experiment_ref = payload.get("experiment_ref", payload.get("experimentRef", payload.get("experiment")))
    return bool(str(project_dir or "").strip() and str(experiment_ref or "").strip())


def _normalize_embedded_config(raw_config: Any) -> Dict[str, Any]:
    if isinstance(raw_config, dict):
        return copy.deepcopy(raw_config)
    if isinstance(raw_config, str):
        text = raw_config.strip()
        if not text:
            raise ValueError("'config' string is empty")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(text)
        if not isinstance(parsed, dict):
            raise ValueError("'config' must decode to a JSON object")
        return parsed
    raise ValueError("'config' must be an object or JSON string")


def _normalize_filter_payload(raw_filters: Any) -> Dict[str, Any]:
    if raw_filters is None:
        return {}
    if isinstance(raw_filters, dict):
        return copy.deepcopy(raw_filters)
    if isinstance(raw_filters, str):
        text = raw_filters.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("'filters' must decode to a JSON object")
        return parsed
    raise ValueError("'filters' must be an object or JSON string")


def _payload_has_redis_config(payload: Dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    if isinstance(payload.get("redis"), dict):
        return True
    if "config" not in payload:
        return False
    try:
        config = _normalize_embedded_config(payload.get("config"))
    except Exception:
        return False
    return isinstance(config.get("redis"), dict)


def _submission_warnings(payload: Dict[str, Any], config: Dict[str, Any]) -> List[Dict[str, Any]]:
    warnings: List[Dict[str, Any]] = []
    if not _payload_has_redis_config(payload):
        warnings.append(
            {
                "type": "redis_config_missing",
                "message": "Redis status publishing is disabled. Add a 'redis' section to enable job status events.",
                "hint": {
                    "redis": {
                        "enabled": True,
                        "url": "redis://127.0.0.1:6379/0",
                        "stream_key": "rayrl:evaluate:events",
                        "job_stream_key": "rayrl:job:events",
                        "maxlen": 100000,
                    }
                },
            }
        )
    elif not bool(config.get("redis", {}).get("enabled", False)):
        warnings.append(
            {
                "type": "redis_config_disabled",
                "message": "Redis config was provided but status publishing is disabled because redis.enabled=false.",
            }
        )
    return warnings


def _collect_unknown_config_paths(config: Any, schema: Any, prefix: str = "") -> List[str]:
    if schema is True or not isinstance(config, dict):
        return []

    unknown: List[str] = []
    if not isinstance(schema, dict):
        return unknown

    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in schema:
            unknown.append(path)
            continue
        unknown.extend(_collect_unknown_config_paths(value, schema[key], path))
    return unknown


def _config_shape_warnings(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    unknown_paths = _collect_unknown_config_paths(config, _KNOWN_CONFIG_TREE)
    if not unknown_paths:
        return []
    return [
        {
            "type": "unknown_config_fields",
            "message": "Request contains fields that are not part of the supported HTTP config schema. They were ignored unless consumed by custom runtime code.",
            "fields": unknown_paths,
        }
    ]


def _job_client(config: Optional[Dict[str, Any]] = None):
    effective_config = _merge_project_backend_defaults(config)
    ray_address = _effective_ray_address(effective_config)
    jobs_api_backend = uses_ray_jobs_api_backend(ray_address=ray_address, config=effective_config)
    if ray_address is None and not ray.is_initialized() and not jobs_api_backend:
        raise ValueError(
            "ray address is not configured; set RAYRL_WARMUP_RAY_ADDRESS/RAY_ADDRESS or submit a job with ray.address first"
        )
    cache_key = _job_client_request_cache_key(ray_address)
    base_cache_key = _job_client_cache_key(ray_address)
    use_existing_local_ray = ray_address is None and ray.is_initialized() and not jobs_api_backend
    desired_signature = "" if use_existing_local_ray else _manager_runtime_env_signature(effective_config)
    desired_manager_config_signature = "" if use_existing_local_ray else _manager_client_config_signature(effective_config)

    with _JOB_CLIENT_CACHE_LOCK:
        cached_client, cached_signature, cached_manager_config_signature = _job_client_cache_entry_parts(
            _JOB_CLIENT_CACHE.get(cache_key)
        )
        if cached_client is None and cache_key != base_cache_key:
            cached_client, cached_signature, cached_manager_config_signature = _job_client_cache_entry_parts(
                _JOB_CLIENT_CACHE.get(base_cache_key)
            )
    if cached_client is not None:
        if cached_manager_config_signature != desired_manager_config_signature:
            if _client_uses_detached_manager(cached_client):
                delete_manager_actor(ray_address=ray_address, config=effective_config)
            _evict_job_client_cache_entry(ray_address)
            cached_client = None
        elif _can_validate_job_client_in_current_thread():
            try:
                _validate_job_client(cached_client)
            except Exception:
                if _client_uses_detached_manager(cached_client):
                    delete_manager_actor(ray_address=ray_address, config=effective_config)
                _evict_job_client_cache_entry(ray_address)
            else:
                with _JOB_CLIENT_CACHE_LOCK:
                    _store_job_client_cache_entry(
                        cache_key,
                        cached_client,
                        desired_signature,
                        desired_manager_config_signature,
                    )
                return cached_client
        elif cached_client is not None:
            with _JOB_CLIENT_CACHE_LOCK:
                _store_job_client_cache_entry(
                    cache_key,
                    cached_client,
                    desired_signature,
                    desired_manager_config_signature,
                )
            return cached_client

    client_config = None if use_existing_local_ray else (effective_config if isinstance(effective_config, dict) else None)
    try:
        client = get_job_service_client(ray_address=ray_address, config=client_config)
    except Exception:
        if cache_key != base_cache_key:
            with _JOB_CLIENT_CACHE_LOCK:
                fallback_client, _, fallback_manager_config_signature = _job_client_cache_entry_parts(
                    _JOB_CLIENT_CACHE.get(base_cache_key)
                )
                if fallback_client is not None and fallback_manager_config_signature == desired_manager_config_signature:
                    _store_job_client_cache_entry(
                        cache_key,
                        fallback_client,
                        desired_signature,
                        desired_manager_config_signature,
                    )
                    return fallback_client
        raise
    if client_config is not None and _can_validate_job_client_in_current_thread():
        try:
            _validate_job_client(client)
        except Exception:
            if _client_uses_detached_manager(client):
                delete_manager_actor(ray_address=ray_address, config=client_config)
            client = get_job_service_client(ray_address=ray_address, config=client_config)
            _validate_job_client(client)
    with _JOB_CLIENT_CACHE_LOCK:
        _store_job_client_cache_entry(
            cache_key,
            client,
            desired_signature,
            desired_manager_config_signature,
        )
    return client


def _is_missing_ray_address_error(exc: Exception) -> bool:
    return "ray address is not configured" in str(exc)


def _has_job_service_context() -> bool:
    return ray.is_initialized() or _effective_ray_address() is not None


def _query_job_client():
    try:
        return _job_client()
    except ValueError as exc:
        if _is_missing_ray_address_error(exc):
            return None
        raise


def _can_validate_job_client_in_current_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


def _raise_bad_request(exc: Exception) -> None:
    raise HTTPException(status_code=400, detail={"type": "validation_error", "message": str(exc)}) from exc


def _raise_not_found(job_id: str) -> None:
    raise HTTPException(status_code=404, detail={"type": "not_found", "message": f"job_id not found: {job_id}"})


def _raise_path_not_found(path: str) -> None:
    raise HTTPException(status_code=404, detail={"type": "path_not_found", "message": f"path not found: {path}"})


def _parse_csv_values(*raw_values: Optional[str]) -> List[str]:
    items: List[str] = []
    for raw_value in raw_values:
        if raw_value is None:
            continue
        for part in str(raw_value).split(","):
            normalized = str(part).strip().lower()
            if normalized and normalized not in items:
                items.append(normalized)
    return items


def _normalize_bool_flag(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return default
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"invalid boolean flag: {value}")


def _strip_job_config_fields(data: Any) -> Any:
    if not isinstance(data, dict):
        return copy.deepcopy(data)
    sanitized = copy.deepcopy(data)
    sanitized.pop("submitted_config", None)
    sanitized.pop("effective_config", None)
    sanitized.pop("resolved_runtime", None)
    return sanitized


def _to_jsonable(data: Any) -> Any:
    from src.entry_service import to_jsonable

    return to_jsonable(data)


def _job_snapshot_response_data(snapshot: Dict[str, Any], *, include_config: bool) -> Dict[str, Any]:
    data = copy.deepcopy(snapshot)
    if include_config:
        return _to_jsonable(data)

    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        data["metadata"] = _strip_job_config_fields(metadata)

    result = data.get("result")
    if isinstance(result, dict):
        data["result"] = _strip_job_config_fields(result)

    return _to_jsonable(data)


def _validated_status_filters(status: Optional[str] = None, statuses: Optional[str] = None) -> List[str]:
    items = _parse_csv_values(status, statuses)
    allowed = {
        "submitted",
        "running",
        "pausing",
        "paused",
        "canceling",
        "canceled",
        "succeeded",
        "failed",
    }
    invalid = [item for item in items if item not in allowed]
    if invalid:
        raise ValueError(f"unsupported job status filter: {', '.join(invalid)}")
    return items


def _validated_task_filters(task: Optional[str] = None, tasks: Optional[str] = None) -> List[str]:
    items = _parse_csv_values(task, tasks)
    allowed = {"train", "evaluate", "run", "train_and_evaluate"}
    invalid = [item for item in items if item not in allowed]
    if invalid:
        raise ValueError(f"unsupported job task filter: {', '.join(invalid)}")
    return items


def _validated_job_id_list(payload: Dict[str, Any]) -> List[str]:
    raw_job_ids = payload.get("job_ids") or payload.get("jobIds")
    if not isinstance(raw_job_ids, list) or not raw_job_ids:
        raise ValueError("'job_ids' must be a non-empty array")
    job_ids: List[str] = []
    for item in raw_job_ids:
        normalized = str(item).strip()
        if not normalized:
            continue
        if normalized not in job_ids:
            job_ids.append(normalized)
    if not job_ids:
        raise ValueError("'job_ids' must contain at least one non-empty job id")
    return job_ids


def _submit_job(payload: Dict[str, Any], task: Optional[str] = None) -> Dict[str, Any]:
    if _is_project_experiment_payload(payload):
        if task is not None:
            _raise_bad_request(
                ValueError("project experiment submissions must use '/experiments/submit'; task is defined by the experiment file")
            )
        try:
            request = _normalize_project_experiment_request(payload)
            validation = _project_execution_service().validate_experiment(
                request["project_dir"],
                request["experiment_ref"],
            )
            if not validation["valid"]:
                raise ValueError("; ".join(validation["errors"]))
            rendered = _project_execution_service().render_experiment(
                request["project_dir"],
                request["experiment_ref"],
            )
            variants = rendered.get("variants")
            warnings = list(validation.get("warnings", []))
            render_warnings = rendered.get("warnings")
            if isinstance(render_warnings, list):
                warnings.extend(str(item) for item in render_warnings)
            render_errors = rendered.get("errors")
            if isinstance(render_errors, list) and render_errors:
                raise ValueError("; ".join(str(item) for item in render_errors))
            if isinstance(variants, list) and len(variants) > 1:
                items = []
                for variant in variants:
                    variant_errors = variant.get("errors")
                    if isinstance(variant_errors, list) and variant_errors:
                        raise ValueError("; ".join(str(item) for item in variant_errors))
                    effective_config = copy.deepcopy(variant.get("effective_config") or {})
                    submit_config = copy.deepcopy(effective_config)
                    submit_config["__prepared_job_config__"] = _prepare_runtime_config_lazy(copy.deepcopy(effective_config))
                    backend_result = _project_job_client(request["project_dir"]).submit_job(submit_config)
                    items.append(
                        {
                            "variant_index": variant.get("variant_index"),
                            "variant_name": variant.get("variant_name"),
                            "sweep_values": copy.deepcopy(variant.get("sweep_values", {})),
                            "job_id": backend_result.get("job_id"),
                            "task": (variant.get("submitted_config") or {}).get("task"),
                            "status": backend_result.get("status", "submitted"),
                        }
                    )
                result = {
                    "mode": "batch",
                    "count": len(items),
                    "task": rendered["submitted_config"]["task"],
                    "status": "submitted",
                    "items": items,
                    "warnings": warnings,
                }
            else:
                effective_config = copy.deepcopy(rendered.get("effective_config") or {})
                submit_config = copy.deepcopy(effective_config)
                submit_config["__prepared_job_config__"] = _prepare_runtime_config_lazy(copy.deepcopy(effective_config))
                backend_result = _project_job_client(request["project_dir"]).submit_job(submit_config)
                result = {
                    "job_id": backend_result["job_id"],
                    "task": rendered["submitted_config"]["task"],
                    "status": backend_result.get("status", "submitted"),
                    "submitted_config": rendered["submitted_config"],
                    "effective_config": rendered["effective_config"],
                    "resolved_runtime": rendered["resolved_runtime"],
                    "artifact_plan": rendered["artifact_plan"],
                    "warnings": warnings,
                }
        except FileNotFoundError as exc:
            _raise_path_not_found(str(exc).split(": ", 1)[-1])
        except ValueError as exc:
            _raise_bad_request(exc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"type": "submit_error", "message": str(exc)}) from exc

        return {
            "success": True,
            "message": "experiment submitted",
            "data": copy.deepcopy(result),
            "error": None,
        }

    try:
        config = _normalize_request_config(payload)
    except Exception as exc:
        _raise_bad_request(exc)
    config = _merge_project_backend_defaults(config, project_dir=_request_project_dir(payload))

    if task:
        config["task"] = task

    shape_warnings = _config_shape_warnings(config)

    try:
        config.setdefault("job_id", uuid.uuid4().hex)
        prepared_config = _prepare_runtime_config_lazy(copy.deepcopy(config))
    except Exception as exc:
        _raise_bad_request(exc)

    try:
        submit_config = copy.deepcopy(config)
        submit_config["__prepared_job_config__"] = copy.deepcopy(prepared_config)
        if (
            _effective_ray_address(config) is None
            and not ray.is_initialized()
            and not uses_ray_jobs_api_backend(config=config)
        ):
            rm.init_ray_connect(ray_address=None, config=None)
        result = _job_client(config).submit_job(submit_config)
    except ValueError as exc:
        if "job_id already exists" in str(exc):
            raise HTTPException(status_code=409, detail={"type": "job_conflict", "message": str(exc)}) from exc
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "submit_error", "message": str(exc)}) from exc

    snapshot = result["snapshot"]
    warnings = _submission_warnings(payload, config) + shape_warnings
    return {
        "success": True,
        "message": "job submitted",
        "data": {
            "job_id": result["job_id"],
            "jobId": result["job_id"],
            "task": result["task"],
            "status": snapshot["status"],
            "snapshot": snapshot,
            "submitted_config": copy.deepcopy(snapshot.get("metadata", {}).get("submitted_config") or {}),
            "effective_config": copy.deepcopy(snapshot.get("metadata", {}).get("effective_config") or {}),
            "resolved_runtime": copy.deepcopy(snapshot.get("metadata", {}).get("resolved_runtime") or {}),
        },
        "error": None,
        "warnings": warnings,
    }


@app.post("/admin/reset-job-manager")
def reset_job_manager(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    body = payload or {}
    ray_address = body.get("ray_address") or body.get("rayAddress") or body.get("address")
    config = body.get("config") if isinstance(body.get("config"), dict) else None
    if config is not None and not ray_address:
        ray_address = config.get("ray", {}).get("address")

    try:
        result = delete_manager_actor(ray_address=ray_address, config=config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "reset_manager_error", "message": str(exc)}) from exc

    _evict_job_client_cache_entry(ray_address)

    return {
        "success": True,
        "message": "job manager reset",
        "data": {
            **result,
            "ray_address": ray_address,
        },
        "error": None,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    ready = _startup_ready()
    return {
        "success": True,
        "message": "ok",
        "data": {
            "service": "rayrl",
            "status": "up" if ready else "degraded",
            "ready": ready,
            "ray_initialized": ray.is_initialized(),
            "startup": copy.deepcopy(_STARTUP_STATE),
        },
        "error": None,
    }


@app.get("/config/templates")
def get_config_templates(
    project_dir: Optional[str] = None,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
    filters: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        filter_payload = _normalize_filter_payload(filters)
        effective_project_dir = str(project_dir or "").strip() or _service_project_dir()
        items = list_config_templates(
            project_dir=effective_project_dir,
            slot=slot,
            module=module,
            class_name=class_name,
            component_name=component_name,
            algorithm=algorithm,
            replaceable=replaceable,
            filters=filter_payload,
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "config_template_error", "message": str(exc)}) from exc

    return {
        "success": True,
        "message": "ok",
        "data": {
            "count": len(items),
            "filters": {
                "slot": slot,
                "module": module,
                "class_name": class_name,
                "component_name": component_name,
                "algorithm": algorithm,
                "replaceable": replaceable,
                "project_dir": effective_project_dir,
                "filters": filter_payload,
            },
            "items": items,
        },
        "error": None,
    }


@app.get("/config/templates/{template_name}")
def get_config_template(template_name: str, project_dir: Optional[str] = None) -> Dict[str, Any]:
    try:
        effective_project_dir = str(project_dir or "").strip() or _service_project_dir()
        data = describe_config_template(template_name, project_dir=effective_project_dir)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail={"type": "config_template_not_found", "message": f"config template not found: {template_name}"},
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "config_template_error", "message": str(exc)}) from exc

    return {
        "success": True,
        "message": "ok",
        "data": data,
        "error": None,
    }


@app.post("/config/templates/resolve")
def resolve_config_template(payload: Dict[str, Any]) -> Dict[str, Any]:
    template_name = payload.get("template_name") or payload.get("templateName")
    template_source = payload.get("template_source") or payload.get("templateSource")
    project_dir = _request_project_dir(payload)
    storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
    slot = payload.get("slot")
    module = payload.get("module")
    class_name = payload.get("class") or payload.get("class_name") or payload.get("className")
    component_name = payload.get("name") or payload.get("component_name") or payload.get("componentName")
    algorithm = payload.get("algorithm")
    replaceable = payload.get("replaceable") if isinstance(payload.get("replaceable"), bool) else None
    try:
        filters = _normalize_filter_payload(payload.get("filters"))
    except Exception as exc:
        _raise_bad_request(exc)

    if not any(
        [
            isinstance(template_name, str) and template_name.strip(),
            isinstance(template_source, str) and template_source.strip(),
            isinstance(module, str) and module.strip(),
            isinstance(component_name, str) and component_name.strip(),
            isinstance(class_name, str) and class_name.strip(),
        ]
    ):
        _raise_bad_request(
            ValueError("template_name/template_source or module + class/name is required for template lookup")
        )
    try:
        data = describe_config_template(
            template_name if isinstance(template_name, str) else None,
            project_dir=project_dir,
            template_source=template_source if isinstance(template_source, str) else None,
            storage=copy.deepcopy(storage),
            slot=slot if isinstance(slot, str) else None,
            module=module if isinstance(module, str) else None,
            class_name=class_name if isinstance(class_name, str) else None,
            component_name=component_name if isinstance(component_name, str) else None,
            algorithm=algorithm if isinstance(algorithm, str) else None,
            replaceable=replaceable,
            filters=filters,
        )
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail={
                "type": "config_template_not_found",
                "message": f"config template not found: {template_name or template_source or module}",
            },
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "config_template_error", "message": str(exc)}) from exc

    return {
        "success": True,
        "message": "ok",
        "data": data,
        "error": None,
    }


@app.post("/config/templates/ui-schema")
def get_config_template_ui_schema(payload: Dict[str, Any]) -> Dict[str, Any]:
    template_name = payload.get("template_name") or payload.get("templateName")
    template_source = payload.get("template_source") or payload.get("templateSource")
    project_dir = _request_project_dir(payload)
    storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
    slot = payload.get("slot")
    module = payload.get("module")
    class_name = payload.get("class") or payload.get("class_name") or payload.get("className")
    component_name = payload.get("name") or payload.get("component_name") or payload.get("componentName")
    algorithm = payload.get("algorithm")
    replaceable = payload.get("replaceable") if isinstance(payload.get("replaceable"), bool) else None
    preserve_environment_sections = bool(
        payload.get("preserve_environment_sections", payload.get("preserveEnvironmentSections", False))
    )
    try:
        filters = _normalize_filter_payload(payload.get("filters"))
    except Exception as exc:
        _raise_bad_request(exc)

    try:
        data = build_template_ui_schema(
            project_dir=project_dir,
            template_name=template_name if isinstance(template_name, str) else None,
            template_source=template_source if isinstance(template_source, str) else None,
            storage=copy.deepcopy(storage),
            slot=slot if isinstance(slot, str) else None,
            module=module if isinstance(module, str) else None,
            class_name=class_name if isinstance(class_name, str) else None,
            component_name=component_name if isinstance(component_name, str) else None,
            algorithm=algorithm if isinstance(algorithm, str) else None,
            replaceable=replaceable,
            filters=filters,
            preserve_environment_sections=preserve_environment_sections,
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "config_template_error", "message": str(exc)}) from exc

    return {
        "success": True,
        "message": "ok",
        "data": data,
        "error": None,
    }


@app.post("/experiments/validate")
async def validate_project_experiment(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        request = _normalize_project_experiment_request(payload)
        data = _project_execution_service().validate_experiment(
            request["project_dir"],
            request["experiment_ref"],
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "experiment_validate_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/experiments/render")
async def render_project_experiment(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        request = _normalize_project_experiment_request(payload)
        data = _project_execution_service().render_experiment(
            request["project_dir"],
            request["experiment_ref"],
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "experiment_render_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/experiments/submit")
async def submit_project_experiment(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _submit_job(payload, task=None)


@app.post("/plans/validate")
async def validate_project_plan(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        request = _normalize_project_plan_request(payload)
        data = _project_execution_service().validate_plan(
            request["project_dir"],
            request["plan_ref"],
            plan=request.get("plan"),
            inputs=request.get("inputs"),
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "plan_validate_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/plans/render")
async def render_project_plan(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        request = _normalize_project_plan_request(payload)
        data = _project_execution_service().render_plan(
            request["project_dir"],
            request["plan_ref"],
            plan=request.get("plan"),
            inputs=request.get("inputs"),
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "plan_render_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/plans/run")
async def run_project_plan(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        request = _normalize_project_plan_request(payload)
        data = _project_execution_service().submit_plan(
            request["project_dir"],
            request["plan_ref"],
            plan=request.get("plan"),
            inputs=request.get("inputs"),
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "plan_run_error", "message": str(exc)}) from exc

    return {"success": True, "message": "submitted", "data": data, "error": None}


@app.post("/functions/call")
async def call_project_function(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        request = _normalize_project_function_request(payload)
        data = _call_project_function(
            request["project_dir"],
            request["module"],
            request["function_name"],
            request["kwargs"],
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "function_call_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.get("/plans")
async def list_plan_runs(
    project_dir: str,
    status: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> Dict[str, Any]:
    try:
        data = _project_execution_service().list_plan_runs(
            project_dir,
            status=status,
            limit=limit,
            offset=offset,
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "plan_list_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/jobs/submit")
async def submit_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _submit_job(payload)


@app.get("/jobs")
async def list_jobs(
    status: Optional[str] = None,
    statuses: Optional[str] = None,
    task: Optional[str] = None,
    tasks: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    include_config: bool = False,
    project_dir: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        status_filters = _validated_status_filters(status, statuses)
        task_filters = _validated_task_filters(task, tasks)
        project_dir_text = str(project_dir or "").strip()
        if project_dir_text:
            client = _project_job_client(project_dir_text)
            summary = client.summarize_jobs(
                statuses=status_filters or None,
                tasks=task_filters or None,
            )
            items = [
                _job_snapshot_response_data(job.to_dict(), include_config=include_config)
                for job in client.list_jobs(
                    statuses=status_filters or None,
                    tasks=task_filters or None,
                    limit=limit,
                    offset=offset,
                )
            ]
        else:
            client = _query_job_client() if _has_job_service_context() else None
            if client is None:
                summary = {"count": 0, "active": 0, "final": 0, "by_status": {}, "by_task": {}}
                items = []
            else:
                summary = client.summarize_jobs(
                    statuses=status_filters or None,
                    tasks=task_filters or None,
                )
                items = [
                    _job_snapshot_response_data(job.to_dict(), include_config=include_config)
                    for job in client.list_jobs(
                        statuses=status_filters or None,
                        tasks=task_filters or None,
                        limit=limit,
                        offset=offset,
                    )
                ]
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except KeyError as exc:
        _raise_not_found(str(exc).strip("'"))
    except ValueError as exc:
        _raise_bad_request(exc)

    return {
        "success": True,
        "message": "ok",
        "data": {
            "count": summary["count"],
            "returned": len(items),
            "limit": limit,
            "offset": offset,
            "filters": {
                "statuses": status_filters,
                "tasks": task_filters,
            },
            "include_config": bool(include_config),
            "items": items,
        },
        "error": None,
    }


@app.get("/jobs/ids")
async def list_job_ids(
    status: Optional[str] = None,
    statuses: Optional[str] = None,
    task: Optional[str] = None,
    tasks: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    project_dir: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        status_filters = _validated_status_filters(status, statuses)
        task_filters = _validated_task_filters(task, tasks)
        project_dir_text = str(project_dir or "").strip()
        if project_dir_text:
            listed = _project_execution_service().list_jobs(
                project_dir=project_dir_text,
                filters={
                    "status": status_filters[0] if len(status_filters) == 1 else None,
                    "statuses": status_filters or None,
                    "task": task_filters[0] if len(task_filters) == 1 else None,
                    "tasks": task_filters or None,
                    "limit": limit,
                    "offset": offset,
                },
            )
            items = copy.deepcopy(listed.get("items", []))
            data = {
                "count": int(listed.get("total", 0) or 0),
                "ids": [item.get("job_id") for item in items if isinstance(item, dict) and item.get("job_id")],
                "items": items,
            }
            summary = {"count": data["count"], "active": 0, "final": 0, "by_status": {}, "by_task": {}}
        else:
            client = _query_job_client() if _has_job_service_context() else None
            if client is None:
                summary = {"count": 0, "active": 0, "final": 0, "by_status": {}, "by_task": {}}
                data = {"count": 0, "ids": [], "items": []}
            else:
                summary = client.summarize_jobs(
                    statuses=status_filters or None,
                    tasks=task_filters or None,
                )
                data = client.list_job_ids(
                    statuses=status_filters or None,
                    tasks=task_filters or None,
                    limit=limit,
                    offset=offset,
                )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)

    return {
        "success": True,
        "message": "ok",
        "data": {
            **data,
            "count": summary["count"],
            "returned": len(data.get("ids", [])),
            "limit": limit,
            "offset": offset,
            "filters": {
                "statuses": status_filters,
                "tasks": task_filters,
            },
        },
        "error": None,
    }


@app.get("/jobs/summary")
async def summarize_jobs(
    status: Optional[str] = None,
    statuses: Optional[str] = None,
    task: Optional[str] = None,
    tasks: Optional[str] = None,
    project_dir: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        status_filters = _validated_status_filters(status, statuses)
        task_filters = _validated_task_filters(task, tasks)
        project_dir_text = str(project_dir or "").strip()
        if project_dir_text:
            listed = _project_execution_service().list_jobs(
                project_dir=project_dir_text,
                filters={
                    "status": status_filters[0] if len(status_filters) == 1 else None,
                    "statuses": status_filters or None,
                    "task": task_filters[0] if len(task_filters) == 1 else None,
                    "tasks": task_filters or None,
                    "limit": 100000,
                    "offset": 0,
                },
            )
            items = listed.get("items", []) if isinstance(listed, dict) else []
            by_status: Dict[str, int] = {}
            by_task: Dict[str, int] = {}
            active = 0
            final = 0
            for item in items:
                if not isinstance(item, dict):
                    continue
                item_status = str(item.get("status") or "")
                item_task = str(item.get("task") or "")
                by_status[item_status] = by_status.get(item_status, 0) + 1
                by_task[item_task] = by_task.get(item_task, 0) + 1
                if item_status in {"submitted", "running", "pausing", "paused", "canceling"}:
                    active += 1
                else:
                    final += 1
            data = {
                "count": len(items),
                "active": active,
                "final": final,
                "by_status": by_status,
                "by_task": by_task,
            }
        else:
            client = _query_job_client() if _has_job_service_context() else None
            data = (
                client.summarize_jobs(
                    statuses=status_filters or None,
                    tasks=task_filters or None,
                )
                if client is not None
                else {"count": 0, "active": 0, "final": 0, "by_status": {}, "by_task": {}}
            )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)

    return {
        "success": True,
        "message": "ok",
        "data": {
            **data,
            "filters": {
                "statuses": status_filters,
                "tasks": task_filters,
            },
        },
        "error": None,
    }


@app.post("/jobs/query")
async def query_jobs(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        job_ids = _validated_job_id_list(payload)
        include_config = _normalize_bool_flag(payload.get("include_config", payload.get("includeConfig")), default=False)
        project_dir = str(payload.get("project_dir", payload.get("projectDir")) or "").strip()
        if project_dir:
            items = []
            missing_ids = []
            for job_id in job_ids:
                try:
                    items.append(
                        _project_execution_service().get_job_result(
                            job_id,
                            project_dir=project_dir,
                            view="full",
                            include_config=include_config,
                        )
                    )
                except KeyError:
                    missing_ids.append(job_id)
            data = {
                "count": len(items),
                "items": items,
                "missing_ids": missing_ids,
                "include_config": bool(include_config),
            }
        else:
            client = _query_job_client() if _has_job_service_context() else None
            data = (
                copy.deepcopy(client.get_jobs(job_ids))
                if client is not None
                else {"count": 0, "items": [], "missing_ids": list(job_ids)}
            )
            data["items"] = [_job_snapshot_response_data(item, include_config=include_config) for item in data.get("items", [])]
            data["include_config"] = bool(include_config)
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)

    return {
        "success": True,
        "message": "ok",
        "data": data,
        "error": None,
    }


@app.post("/train")
async def train(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        config = _normalize_request_config(payload)
        config.setdefault("task", "train")
        result = _run_config_lazy(config)
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "internal_error", "message": str(exc)}) from exc

    return {
        "success": True,
        "message": "training completed",
        "data": result,
        "error": None,
    }


@app.post("/train/async")
async def train_async(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _submit_job(payload, task="train")


@app.post("/train-and-evaluate")
async def train_and_evaluate_async(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _submit_job(payload, task="train_and_evaluate")


@app.post("/evaluate")
async def evaluate_async(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _submit_job(payload, task="evaluate")


@app.post("/run")
async def run_async(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _submit_job(payload, task="run")


@app.post("/files/list")
def list_files(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        path = payload.get("path")
        include_hidden = bool(payload.get("include_hidden", False))
        limit = int(payload.get("limit", 1000))
        data = browse_path(path, include_hidden=include_hidden, limit=limit)
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "file_list_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/data/evaluations/query")
def query_evaluations(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        roots = payload.get("roots")
        if not isinstance(roots, list) or not roots:
            raise ValueError("roots must be a non-empty list")
        filters = payload.get("filters") if isinstance(payload.get("filters"), dict) else {}
        storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
        recursive = bool(payload.get("recursive", True))
        offset = int(payload.get("offset", 0))
        limit = int(payload.get("limit", 100))
        sort_by = payload.get("sort_by", payload.get("sortBy", "created_at"))
        sort_order = payload.get("sort_order", payload.get("sortOrder", "desc"))
        group_by = payload.get("group_by", payload.get("groupBy"))
        include_artifact_index = bool(payload.get("include_artifact_index", payload.get("includeArtifactIndex", False)))
        include_evaluation_results = bool(
            payload.get("include_evaluation_results", payload.get("includeEvaluationResults", False))
        )
        data = query_evaluation_data(
            roots=roots,
            filters=filters,
            storage=storage,
            recursive=recursive,
            offset=offset,
            limit=limit,
            sort_by=sort_by,
            sort_order=sort_order,
            include_artifact_index=include_artifact_index,
            include_evaluation_results=include_evaluation_results,
            group_by=group_by,
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "evaluation_data_query_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/data/evaluations/detail")
def get_evaluation_detail(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        path = payload.get("path")
        storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
        include_artifact_index = bool(payload.get("include_artifact_index", payload.get("includeArtifactIndex", True)))
        include_evaluation_results = bool(
            payload.get("include_evaluation_results", payload.get("includeEvaluationResults", True))
        )
        step_trace_payload = payload.get("step_trace") if isinstance(payload.get("step_trace"), dict) else None
        data = get_evaluation_data_detail(
            path=path,
            storage=storage,
            include_artifact_index=include_artifact_index,
            include_evaluation_results=include_evaluation_results,
            step_trace_query=step_trace_payload,
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "evaluation_data_detail_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/data/evaluations/export/csv")
def export_evaluation_csv(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        roots = payload.get("roots")
        if not isinstance(roots, list) or not roots:
            raise ValueError("roots must be a non-empty list")
        query = payload.get("query")
        output = payload.get("output")
        if not isinstance(query, dict):
            raise ValueError("query must be an object")
        if not isinstance(output, dict):
            raise ValueError("output must be an object")
        filters = payload.get("filters") if isinstance(payload.get("filters"), dict) else {}
        storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
        recursive = bool(payload.get("recursive", True))
        data = export_evaluation_query_csv(
            roots=roots,
            query=query,
            output=output,
            filters=filters,
            storage=storage,
            recursive=recursive,
        )
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "evaluation_data_export_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/data/evaluations/step-trace/download")
def download_evaluation_step_trace(payload: Dict[str, Any]) -> StreamingResponse:
    try:
        path = payload.get("path")
        storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
        episode = payload.get("episode")
        start_step = payload.get("start_step", payload.get("startStep"))
        end_step = payload.get("end_step", payload.get("endStep"))
        limit = payload.get("limit")
        format_name = str(payload.get("format", "jsonl.gz") or "jsonl.gz").strip().lower()
        if start_step is not None and end_step is not None and int(start_step) > int(end_step):
            _raise_bad_request(ValueError("start_step cannot be greater than end_step"))
        if format_name not in {"jsonl", "jsonl.gz"}:
            _raise_bad_request(ValueError("format must be one of: jsonl, jsonl.gz"))
        detail = get_evaluation_data_detail(
            path=path,
            storage=storage,
            include_artifact_index=False,
            include_evaluation_results=False,
            step_trace_query=None,
        )
        record = detail.get("record") if isinstance(detail, dict) else None
        step_trace_path = ((record or {}).get("paths") or {}).get("step_trace_path")
        if not step_trace_path:
            raise FileNotFoundError(f"step trace not found for evaluation data: {path}")
        resolved_trace = materialize_step_trace_source(step_trace_path, storage=storage)
        line_stream = iter_step_trace_lines(
            resolved_trace,
            episode=episode,
            start_step=start_step,
            end_step=end_step,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail={"type": "step_trace_not_found", "message": str(exc)}) from exc
    except ValueError as exc:
        _raise_bad_request(exc)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={"type": "evaluation_step_trace_download_error", "message": str(exc)},
        ) from exc

    record_id = str((record or {}).get("job_id") or (record or {}).get("id") or "evaluation")
    extension = "jsonl.gz" if format_name == "jsonl.gz" else "jsonl"
    filename = str(payload.get("filename") or f"{record_id}_step_trace.{extension}")
    if format_name == "jsonl.gz":
        return StreamingResponse(
            _stream_gzip_bytes(line_stream),
            media_type="application/gzip",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Encoding": "gzip",
            },
        )
    return StreamingResponse(
        line_stream,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/files/nfs-mounts")
def get_nfs_mounts() -> Dict[str, Any]:
    try:
        data = list_nfs_mounts()
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "nfs_mount_list_error", "message": str(exc)}) from exc

    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/files/mount-nfs")
def mount_nfs(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        data = mount_nfs_share(
            server=payload.get("server"),
            export_path=payload.get("export_path"),
            mount_point=payload.get("mount_point"),
            port=payload.get("port"),
            fs_type=payload.get("fs_type", "nfs"),
            options=payload.get("options"),
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except subprocess.CalledProcessError as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "type": "nfs_mount_error",
                "message": f"mount command failed for {payload.get('server')}:{payload.get('export_path')} -> {payload.get('mount_point')}",
                "command": exc.cmd,
                "returncode": exc.returncode,
                "stdout": exc.stdout,
                "stderr": exc.stderr,
                "hint": "Check mount permissions on this host/container, confirm the export path exists, and verify the NFS server/port are reachable.",
            },
        ) from exc
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "nfs_mount_error", "message": str(exc)}) from exc

    return {"success": True, "message": "nfs mounted", "data": data, "error": None}


@app.post("/files/unmount-nfs")
def unmount_nfs(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        data = unmount_nfs_share(
            mount_point=payload.get("mount_point"),
            lazy=payload.get("lazy", False),
            force=payload.get("force", False),
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except subprocess.CalledProcessError as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "type": "nfs_unmount_error",
                "message": f"umount command failed for {payload.get('mount_point')}",
                "command": exc.cmd,
                "returncode": exc.returncode,
                "stdout": exc.stdout,
                "stderr": exc.stderr,
                "hint": "Check whether the mount point is currently mounted and whether this process has permission to unmount it.",
            },
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "nfs_unmount_error", "message": str(exc)}) from exc

    return {"success": True, "message": "nfs unmounted", "data": data, "error": None}


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str, include_config: bool = False, project_dir: Optional[str] = None) -> Dict[str, Any]:
    project_dir_text = str(project_dir or "").strip()
    if project_dir_text:
        try:
            data = _project_execution_service().query_job(job_id, project_dir=project_dir_text)
        except FileNotFoundError as exc:
            _raise_path_not_found(str(exc).split(": ", 1)[-1])
        except KeyError:
            _raise_not_found(job_id)
        except ValueError as exc:
            _raise_bad_request(exc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc
        return {"success": True, "message": "ok", "data": data, "error": None}

    try:
        client = _query_job_client() if _has_job_service_context() else None
        if client is None:
            _raise_not_found(job_id)
        job = client.get_job(job_id)
    except HTTPException:
        raise
    except KeyError:
        _raise_not_found(job_id)
    except ValueError as exc:
        if _is_missing_ray_address_error(exc):
            _raise_not_found(job_id)
        raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc

    return {
        "success": True,
        "message": "ok",
        "data": _job_snapshot_response_data(job.to_dict(), include_config=include_config),
        "error": None,
    }


@app.get("/plans/{plan_run_id}")
async def get_plan_status(plan_run_id: str, project_dir: str) -> Dict[str, Any]:
    try:
        data = _project_execution_service().query_plan(project_dir, plan_run_id)
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"type": "plan_not_found", "message": str(exc)}) from exc
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "plan_status_error", "message": str(exc)}) from exc
    return {"success": True, "message": "ok", "data": data, "error": None}


@app.get("/plans/{plan_run_id}/result")
async def get_plan_result(plan_run_id: str, project_dir: str) -> Dict[str, Any]:
    try:
        data = _project_execution_service().get_plan_result(project_dir, plan_run_id)
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"type": "plan_not_found", "message": str(exc)}) from exc
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "plan_result_error", "message": str(exc)}) from exc
    return {"success": True, "message": "ok", "data": data, "error": None}


@app.get("/plans/{plan_run_id}/logs")
async def get_plan_logs(plan_run_id: str, project_dir: str, tail: int = 200) -> Dict[str, Any]:
    try:
        data = _project_execution_service().get_plan_logs(project_dir, plan_run_id, tail=tail)
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"type": "plan_not_found", "message": str(exc)}) from exc
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "plan_logs_error", "message": str(exc)}) from exc
    return {"success": True, "message": "ok", "data": data, "error": None}


@app.get("/jobs/{job_id}/result")
async def get_job_result(job_id: str, include_config: bool = False, view: str = "full", project_dir: Optional[str] = None) -> Dict[str, Any]:
    project_dir_text = str(project_dir or "").strip()
    if project_dir_text:
        try:
            data = _project_execution_service().get_job_result(
                job_id,
                project_dir=project_dir_text,
                view=view,
                include_config=include_config,
            )
        except FileNotFoundError as exc:
            _raise_path_not_found(str(exc).split(": ", 1)[-1])
        except KeyError:
            _raise_not_found(job_id)
        except ValueError as exc:
            _raise_bad_request(exc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc
        message = "success" if str(data.get("status")) == "succeeded" else "result not ready"
        code = 0 if str(data.get("status")) != "failed" else 1
        if data.get("job_id") and not data.get("jobId"):
            data["jobId"] = data["job_id"]
        return {"code": code, "message": message, "data": data}

    try:
        client = _query_job_client() if _has_job_service_context() else None
        if client is None:
            _raise_not_found(job_id)
        job = client.get_job(job_id)
    except HTTPException:
        raise
    except KeyError:
        _raise_not_found(job_id)
    except ValueError as exc:
        if _is_missing_ray_address_error(exc):
            _raise_not_found(job_id)
        raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc

    payload = {
        "jobId": job.job_id,
        "job_id": job.job_id,
        "task": job.task,
        "status": job.status,
        "message": job.message,
        "completed_iterations": job.completed_iterations,
        "total_iterations": job.total_iterations,
        "progress_percent": job.progress_percent,
        "result": _strip_job_config_fields(job.result) if isinstance(job.result, dict) and not include_config else job.result,
        "error": job.error,
        "submitted_config": copy.deepcopy(job.metadata.get("submitted_config") or {}),
        "effective_config": copy.deepcopy(job.metadata.get("effective_config") or {}),
        "resolved_runtime": copy.deepcopy(job.metadata.get("resolved_runtime") or {}),
    }
    data = filter_job_result_payload(payload, view=view, include_config=include_config)
    if data.get("job_id") and not data.get("jobId"):
        data["jobId"] = data["job_id"]
    message = "success" if job.status == "succeeded" else "result not ready"
    code = 0 if job.status != "failed" else 1
    return {"code": code, "message": message, "data": data}


@app.get("/jobs/{job_id}/step-trace")
async def get_job_step_trace(
    job_id: str,
    episode: Optional[int] = None,
    start_step: Optional[int] = None,
    end_step: Optional[int] = None,
    limit: Optional[int] = 20,
    project_dir: Optional[str] = None,
) -> Dict[str, Any]:
    if start_step is not None and end_step is not None and int(start_step) > int(end_step):
        _raise_bad_request(ValueError("--start_step cannot be greater than --end_step"))
    project_dir_text = str(project_dir or "").strip()
    if project_dir_text:
        try:
            data = _project_execution_service().get_job_step_trace(
                job_id,
                project_dir=project_dir_text,
                episode=episode,
                start_step=start_step,
                end_step=end_step,
                limit=limit,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail={"type": "step_trace_not_found", "message": str(exc)}) from exc
        except KeyError:
            _raise_not_found(job_id)
        except ValueError as exc:
            _raise_bad_request(exc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"type": "step_trace_error", "message": str(exc)}) from exc
        if data.get("job_id") and not data.get("jobId"):
            data["jobId"] = data["job_id"]
        return {"success": True, "message": "ok", "data": data, "error": None}

    try:
        client = _query_job_client() if _has_job_service_context() else None
        if client is None:
            _raise_not_found(job_id)
        job = client.get_job(job_id)
    except HTTPException:
        raise
    except KeyError:
        _raise_not_found(job_id)
    except ValueError as exc:
        if _is_missing_ray_address_error(exc):
            _raise_not_found(job_id)
        raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc

    payload = {
        "jobId": job.job_id,
        "job_id": job.job_id,
        "task": job.task,
        "status": job.status,
        "message": job.message,
        "completed_iterations": job.completed_iterations,
        "total_iterations": job.total_iterations,
        "progress_percent": job.progress_percent,
        "result": job.result,
        "error": job.error,
        "submitted_config": copy.deepcopy(job.metadata.get("submitted_config") or {}),
        "effective_config": copy.deepcopy(job.metadata.get("effective_config") or {}),
        "resolved_runtime": copy.deepcopy(job.metadata.get("resolved_runtime") or {}),
    }
    filtered = filter_job_result_payload(payload, view="artifacts", include_config=False)
    step_trace_path = result_step_trace_path(filtered)
    if not step_trace_path:
        raise HTTPException(
            status_code=404,
            detail={
                "type": "step_trace_not_found",
                "message": f"job {job_id} does not expose a step trace path. Enable evaluation.step_trace.enabled first.",
            },
        )
    try:
        resolved_path = materialize_step_trace_source(step_trace_path)
        data = read_step_trace_records(
            resolved_path,
            episode=episode,
            start_step=start_step,
            end_step=end_step,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail={"type": "step_trace_not_found", "message": str(exc)}) from exc
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "step_trace_error", "message": str(exc)}) from exc
    data["job_id"] = job_id
    data["jobId"] = job_id
    return {"success": True, "message": "ok", "data": data, "error": None}


@app.post("/jobs/{job_id}/interrupt")
async def interrupt_job(job_id: str, include_config: bool = False) -> Dict[str, Any]:
    try:
        snapshot = _job_client().interrupt_job(job_id)
    except KeyError:
        _raise_not_found(job_id)
    return {
        "success": True,
        "message": "interrupt request accepted",
        "data": _job_snapshot_response_data(snapshot.to_dict(), include_config=include_config),
        "error": None,
    }


@app.post("/jobs/{job_id}/resume")
async def resume_job(job_id: str, include_config: bool = False) -> Dict[str, Any]:
    try:
        snapshot = _job_client().resume_job(job_id)
    except KeyError:
        _raise_not_found(job_id)
    return {
        "success": True,
        "message": "resume request accepted",
        "data": _job_snapshot_response_data(snapshot.to_dict(), include_config=include_config),
        "error": None,
    }


@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, include_config: bool = False, project_dir: Optional[str] = None) -> Dict[str, Any]:
    project_dir_text = str(project_dir or "").strip()
    if project_dir_text:
        try:
            data = _project_execution_service().cancel_job(job_id, project_dir=project_dir_text)
        except FileNotFoundError as exc:
            _raise_path_not_found(str(exc).split(": ", 1)[-1])
        except KeyError:
            _raise_not_found(job_id)
        except ValueError as exc:
            _raise_bad_request(exc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc
        return {"success": True, "message": "cancel request accepted", "data": data, "error": None}

    try:
        snapshot = _job_client().cancel_job(job_id)
    except KeyError:
        _raise_not_found(job_id)
    return {
        "success": True,
        "message": "cancel request accepted",
        "data": _job_snapshot_response_data(snapshot.to_dict(), include_config=include_config),
        "error": None,
    }


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str) -> Dict[str, Any]:
    try:
        result = _job_client().delete_job(job_id)
    except KeyError:
        _raise_not_found(job_id)
    return {"success": True, "message": "job deleted", "data": result, "error": None}


@app.get("/jobs/{job_id}/logs")
async def get_job_logs(job_id: str, tail: int = 200, project_dir: Optional[str] = None) -> Dict[str, Any]:
    project_dir_text = str(project_dir or "").strip()
    if project_dir_text:
        try:
            data = _project_execution_service().get_job_logs(job_id, project_dir=project_dir_text, tail=tail)
        except FileNotFoundError as exc:
            _raise_path_not_found(str(exc).split(": ", 1)[-1])
        except KeyError:
            _raise_not_found(job_id)
        except ValueError as exc:
            _raise_bad_request(exc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"type": "job_error", "message": str(exc)}) from exc
        return {"success": True, "message": "ok", "data": data, "error": None}

    try:
        data = _job_client().get_logs(job_id, tail=tail)
    except KeyError:
        _raise_not_found(job_id)
    return {"success": True, "message": "ok", "data": data, "error": None}


@app.get("/jobs/{job_id}/latest-frame")
async def get_latest_frame(job_id: str) -> Dict[str, Any]:
    try:
        data = _job_client().get_latest_frame(job_id)
    except KeyError:
        _raise_not_found(job_id)
    if data.get("frame") is None:
        return {"code": 0, "message": "no frame yet", "data": data}
    return {"code": 0, "message": "success", "data": data["frame"]}


@app.get("/jobs/{job_id}/frames")
async def get_frames(job_id: str, limit: int = 100) -> Dict[str, Any]:
    try:
        data = _job_client().get_frames(job_id, limit=limit)
    except KeyError:
        _raise_not_found(job_id)
    return {"code": 0, "message": "success", "data": data}
