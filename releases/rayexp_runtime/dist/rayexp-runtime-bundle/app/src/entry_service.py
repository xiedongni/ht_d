import copy
import importlib
import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import urllib.parse
import urllib.request

import numpy as np
import ray

from src.config_runtime import apply_config_processors, resolve_config_references, call_component
import src.ray_manager as rm
from src.runtime_extensions import ensure_remote_workspaces
from src.engine.training_coordinator import (
    CheckpointCallback,
    TensorboardCallback,
    TrainingCoordinator,
    build_algorithm,
)
from src.http_file_storage import extract_directory_bundle, is_directory_bundle, is_http_url, materialize_http_artifact
from src.logging_utils import setup_logging
from src.object_storage import is_object_storage_uri, materialize_object_storage_artifact
from src.redis_publisher import build_event, create_redis_publisher_from_config
from src.service.remote_task_runner import run_remote_service_task
from src.storage_utils import apply_storage_layout, ensure_job_id, persist_artifact_index
from src.tensorboard_export import maybe_export_job_data_to_tensorboard


# 服务级全局状态：用于复用 Ray 连接，避免每次请求重复初始化
_RAY_INIT_LOCK = threading.Lock()
_RAY_INITIALIZED = False
_RAY_ADDRESS: Optional[str] = None
EXPERIMENT_RECORD_KEY = "__experiment_config_record__"


def _normalize_config(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    归一化服务请求配置。

    目标：让 Java 侧可以先传最小 JSON，避免因缺省字段触发 NoneType 错误。
    """
    normalized = resolve_config_references(copy.deepcopy(config_dict))
    original_env_cfg = config_dict.get("environment", {}) if isinstance(config_dict.get("environment", {}), dict) else {}

    ray_cfg = normalized.setdefault("ray", {})
    remote_cfg = ray_cfg.setdefault("remote", {})
    remote_cfg.setdefault("num_cpus_per_task", 1)
    remote_cfg.setdefault("num_gpus_per_task", 0)

    training_cfg = normalized.setdefault("training", {})
    training_cfg.setdefault("module", "src.impl.rllib_rl")
    training_cfg.setdefault("name", "RLlibRL")
    training_cfg.setdefault("algorithm", "PPO")
    training_cfg.setdefault("policy", "MlpPolicy")
    training_cfg.setdefault("total_timesteps", 3000)
    # 兼容项目内同时存在 n_envs / num_envs 两种命名
    training_cfg.setdefault("n_envs", training_cfg.get("num_envs", 1))
    training_cfg.setdefault("checkpoint_dir", "./checkpoints")
    training_cfg.setdefault("save_freq", 10000)
    training_cfg.setdefault("num_envs", 1)

    env_cfg = normalized.setdefault("environment", {})
    env_cfg.setdefault("module", "src.envs.ob_gym_multi")
    env_cfg.setdefault("class", "MultiAgentOrbitalEnv")
    env_cfg.setdefault("multi_agent_env", True)
    env_cfg.setdefault("training_agent_key", "red_0")
    env_cfg.setdefault("adapter", {"module": "src.engine.rllib_env", "name": "SingleAgentRLlibAdapter"})
    env_cfg.setdefault("wrappers", [])

    # 为多智能体补最小可运行的其他策略体配置
    if "agents" not in env_cfg and not original_env_cfg:
        env_cfg["agents"] = {
            "red_1": {"config_path": "configs/agents/red_agent.yaml"},
            "blue_0": {"config_path": "configs/agents/blue_agent.yaml"},
            "blue_1": {"module": "src.impl.basic_policy", "name": "BasicPolicy", "policy": "random_B_impulse"},
        }

    normalized.setdefault("task", "train")
    # 服务模式优先保证训练主流程可用，默认关闭训练后评估
    normalized.setdefault("evaluate_after_training", False)

    service_cfg = normalized.setdefault("service", {})
    # 默认关闭训练远程任务的runtime_env，避免每次请求都在集群侧重复安装依赖导致长时间无响应
    service_cfg.setdefault("disable_train_runtime_env", True)
    service_cfg.setdefault("log_stage", True)
    service_cfg.setdefault(
        "task_handlers",
        {
            "train": {"module": "src.service.task_handlers", "name": "train_service_task_handler"},
            "train_and_evaluate": {
                "module": "src.service.task_handlers",
                "name": "train_and_evaluate_service_task_handler",
            },
            "evaluate": {"module": "src.service.task_handlers", "name": "evaluate_service_task_handler"},
            "run": {"module": "src.service.task_handlers", "name": "run_service_task_handler"},
        },
    )
    service_cfg.setdefault(
        "managed_job_handlers",
        {
            "train": {"module": "src.service.task_handlers", "name": "train_managed_job_handler"},
            "train_and_evaluate": {
                "module": "src.service.task_handlers",
                "name": "train_and_evaluate_managed_job_handler",
            },
            "evaluate": {"module": "src.service.task_handlers", "name": "evaluate_managed_job_handler"},
            "run": {"module": "src.service.task_handlers", "name": "run_managed_job_handler"},
        },
    )
    service_cfg.setdefault(
        "task_options",
        {
            "train": {"supports_resume": True},
            "train_and_evaluate": {"supports_resume": True},
            "evaluate": {"supports_resume": False},
            "run": {"supports_resume": False},
        },
    )

    run_cfg = normalized.setdefault("run", {})
    run_cfg.setdefault("max_steps", 1000)
    run_cfg.setdefault("frame_buffer_size", 200)
    run_cfg.setdefault("deterministic", True)

    redis_cfg = normalized.setdefault("redis", {})
    redis_cfg.setdefault("enabled", False)
    redis_cfg.setdefault("url", "redis://127.0.0.1:6379/0")
    redis_cfg.setdefault("stream_key", "rayrl:evaluate:events")
    redis_cfg.setdefault("job_stream_key", "rayrl:job:events")
    redis_cfg.setdefault("maxlen", 100000)
    normalized.setdefault("config_processors", [])
    return normalized


def _bridge_split_http_environment_config(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Support HTTP payloads that separate runtime environment entry fields and
    simulation parameters:

    {
      "environment": {"module": "...", "class": "...", ...},
      "simulation": {"dt": 10.0, ...}
    }

    Legacy flat environment configs remain supported. When both are present,
    explicit keys under ``environment`` override ``simulation``.
    """
    if not isinstance(config_dict, dict):
        raise TypeError("config_dict must be a dict")

    bridged = copy.deepcopy(config_dict)
    raw_environment = bridged.get("environment")
    raw_simulation = bridged.get("simulation")

    if raw_environment is not None and not isinstance(raw_environment, dict):
        raise TypeError("environment must be a mapping when provided")
    if raw_simulation is not None and not isinstance(raw_simulation, dict):
        raise TypeError("simulation must be a mapping when provided")

    environment_cfg = copy.deepcopy(raw_environment or {})
    explicit_environment_cfg = (
        copy.deepcopy(environment_cfg.get("environment")) if isinstance(environment_cfg.get("environment"), dict) else {}
    )
    nested_simulation_cfg = (
        copy.deepcopy(environment_cfg.get("simulation")) if isinstance(environment_cfg.get("simulation"), dict) else {}
    )
    top_level_simulation_cfg = copy.deepcopy(raw_simulation or {})

    if not top_level_simulation_cfg and not explicit_environment_cfg and not nested_simulation_cfg:
        return bridged

    flat_environment_cfg = {
        key: copy.deepcopy(value)
        for key, value in environment_cfg.items()
        if key not in {"environment", "simulation"}
    }
    merged_simulation_cfg = copy.deepcopy(nested_simulation_cfg)
    for key, value in top_level_simulation_cfg.items():
        merged_simulation_cfg[key] = copy.deepcopy(value)

    merged_environment = copy.deepcopy(merged_simulation_cfg)
    for key, value in flat_environment_cfg.items():
        merged_environment[key] = copy.deepcopy(value)
    for key, value in explicit_environment_cfg.items():
        merged_environment[key] = copy.deepcopy(value)

    if merged_simulation_cfg:
        merged_environment["simulation"] = copy.deepcopy(merged_simulation_cfg)
    if explicit_environment_cfg:
        merged_environment["environment"] = copy.deepcopy(explicit_environment_cfg)

    bridged["environment"] = merged_environment
    return bridged


def _component_identity(component_config: Any) -> tuple[str, str]:
    if not isinstance(component_config, dict):
        return "", ""
    return (
        str(component_config.get("module") or "").strip(),
        str(component_config.get("name") or component_config.get("class") or "").strip(),
    )


def _agent_config_source(raw_agent_config: Any) -> str:
    if not isinstance(raw_agent_config, dict):
        return "inline config"
    config_path = str(raw_agent_config.get("config_path") or "").strip()
    if config_path:
        return f"config_path={config_path}"
    return "inline config"


def _local_workspace_root_from_uri(uri: str) -> Optional[Path]:
    text = str(uri or "").strip()
    if not text:
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme in {"", None}:
        return Path(text).expanduser().resolve()
    if parsed.scheme == "file":
        return Path(urllib.request.url2pathname(parsed.path)).resolve()
    return None


def _workspace_python_paths(config: Dict[str, Any]) -> list[str]:
    runtime_extensions = config.get("runtime_extensions", {}) if isinstance(config, dict) else {}
    if not isinstance(runtime_extensions, dict):
        return []
    workspace_items = runtime_extensions.get("resolved_workspaces") or runtime_extensions.get("workspaces") or []
    if not isinstance(workspace_items, list):
        return []

    paths: list[str] = []
    for workspace in workspace_items:
        if not isinstance(workspace, dict):
            continue
        if not bool(workspace.get("add_to_pythonpath", True)):
            continue

        python_paths = workspace.get("python_paths")
        if isinstance(python_paths, list) and python_paths:
            if "local_path" in workspace:
                for entry in python_paths:
                    normalized = str(entry).strip()
                    if normalized and normalized not in paths:
                        paths.append(normalized)
                continue

        local_root = _local_workspace_root_from_uri(str(workspace.get("uri") or workspace.get("path") or ""))
        if local_root is None or not local_root.exists():
            continue

        path_entries = workspace.get("python_paths")
        if not isinstance(path_entries, list) or not path_entries:
            path_entries = ["."]
        for entry in path_entries:
            normalized_entry = str(entry).strip() or "."
            resolved = (local_root / normalized_entry).resolve() if normalized_entry not in {"", "."} else local_root
            if not resolved.exists():
                continue
            resolved_text = resolved.as_posix()
            if resolved_text not in paths:
                paths.append(resolved_text)
    return paths


@contextmanager
def _workspace_import_context(config: Dict[str, Any]):
    added_paths: list[str] = []
    for path in reversed(_workspace_python_paths(config)):
        if path in sys.path:
            continue
        sys.path.insert(0, path)
        added_paths.append(path)
    if added_paths:
        importlib.invalidate_caches()
    try:
        yield
    finally:
        for path in added_paths:
            try:
                sys.path.remove(path)
            except ValueError:
                pass
        if added_paths:
            importlib.invalidate_caches()


def _validate_prepared_service_config(submitted_config: Dict[str, Any], prepared_config: Dict[str, Any]) -> None:
    issues: list[str] = []
    workspace_paths = _workspace_python_paths(prepared_config)
    submitted_runtime_extensions = (
        submitted_config.get("runtime_extensions", {})
        if isinstance(submitted_config.get("runtime_extensions"), dict)
        else {}
    )
    submitted_workspaces = submitted_runtime_extensions.get("workspaces")
    explicit_empty_workspaces = isinstance(submitted_workspaces, list) and len(submitted_workspaces) == 0

    env_cfg = prepared_config.get("environment", {}) if isinstance(prepared_config.get("environment"), dict) else {}
    submitted_env_cfg = (
        submitted_config.get("environment", {}) if isinstance(submitted_config.get("environment"), dict) else {}
    )
    prepared_agents = env_cfg.get("agents", {}) if isinstance(env_cfg.get("agents"), dict) else {}
    submitted_agents = submitted_env_cfg.get("agents", {}) if isinstance(submitted_env_cfg.get("agents"), dict) else {}

    training_cfg = prepared_config.get("training", {}) if isinstance(prepared_config.get("training"), dict) else {}
    training_module, training_name = _component_identity(training_cfg)
    training_agent_key = str(env_cfg.get("training_agent_key") or "").strip()

    trainable_agent_components = {
        ("src.impl.ai_policy", "AIPolicy"),
        ("src.impl.stable_baseline_rl", "SBRL"),
        ("src.impl.rllib_rl", "RLlibRL"),
    }

    for agent_id, agent_cfg in prepared_agents.items():
        if not isinstance(agent_cfg, dict):
            continue
        source = _agent_config_source(submitted_agents.get(agent_id))
        agent_module, agent_name = _component_identity(agent_cfg)
        inference_only = bool(agent_cfg.get("inference_only", False))
        agent_desc = f"{agent_module}.{agent_name}"
        if (agent_module, agent_name) == ("src.impl.ai_policy", "AIPolicy"):
            nested_module = str(agent_cfg.get("ai_module") or "").strip()
            nested_name = str(agent_cfg.get("ai_name") or "").strip()
            if nested_module or nested_name:
                agent_desc = f"{agent_desc} -> {nested_module}.{nested_name}".strip()

        if (agent_module, agent_name) in trainable_agent_components:
            if training_agent_key and agent_id == training_agent_key and (training_module, training_name) == (
                "src.impl.rllib_rl",
                "RLlibRL",
            ):
                issues.append(
                    f"environment.agents.{agent_id} ({source}) resolves to {agent_desc}, "
                    f"which conflicts with top-level training {training_module}.{training_name} "
                    f"for training_agent_key={training_agent_key}. Remove this agent entry or replace it with a scripted policy."
                )
            elif not inference_only:
                issues.append(
                    f"environment.agents.{agent_id} ({source}) resolves to trainable component "
                    f"{agent_desc}. HTTP service mode only supports scripted/inference policies in environment.agents; "
                    "trainable agents must be defined by the top-level training section. "
                    "If this agent should run as a teammate/opponent policy, set inference_only=true and optionally provide model_path."
                )

        if (agent_module, agent_name) == ("src.impl.basic_policy", "BasicPolicy"):
            policy_module = str(agent_cfg.get("policy_module") or "").strip()
            policy_class = str(agent_cfg.get("policy_class") or "").strip()
            policy_name = str(agent_cfg.get("policy") or "").strip()
            target_name = policy_class or policy_name
            target_field = "policy_class" if policy_class else "policy"
            if policy_module:
                try:
                    with _workspace_import_context(prepared_config):
                        policy_owner = importlib.import_module(policy_module)
                except Exception as exc:
                    workspace_hint = ""
                    if explicit_empty_workspaces:
                        workspace_hint = (
                            " The submitted config sets runtime_extensions.workspaces=[]; "
                            "project-local modules will not be available to the HTTP daemon or the Ray job unless they are "
                            "already installed in the service/cluster environment."
                        )
                    elif not workspace_paths:
                        workspace_hint = (
                            " No active project workspace paths were resolved for this request, so project-local modules may be "
                            "unavailable to the HTTP daemon and the Ray job."
                        )
                    issues.append(
                        f"environment.agents.{agent_id}.policy_module='{policy_module}' ({source}) cannot be imported: {exc}. "
                        "Use a valid module path, for example 'src.envs.ob_gym_multi_satellite'."
                        f"{workspace_hint}"
                    )
                else:
                    if target_name and not hasattr(policy_owner, target_name):
                        issues.append(
                            f"environment.agents.{agent_id}.{target_field}='{target_name}' ({source}) was not found in "
                            f"policy_module='{policy_module}'."
                        )

    if issues:
        raise ValueError("; ".join(issues))


def prepare_runtime_config(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    submitted = copy.deepcopy(config_dict)
    prepared = resolve_config_references(copy.deepcopy(config_dict))
    prepared = ensure_remote_workspaces(prepared)
    prepared = apply_config_processors(prepared)
    prepared = ensure_remote_workspaces(prepared)
    prepared = _bridge_split_http_environment_config(prepared)
    prepared = _normalize_config(prepared)
    _validate_prepared_service_config(submitted, prepared)
    if bool(prepared.get("storage", {}).get("enabled", False)):
        ensure_job_id(prepared)
        prepared = apply_storage_layout(prepared)
    return prepared


def _materialize_effective_config(prepared_config: Dict[str, Any]) -> Dict[str, Any]:
    effective = copy.deepcopy(prepared_config)
    training_cfg = effective.get("training", {})
    effective.setdefault("resolved_runtime", {})
    effective["resolved_runtime"]["ray"] = copy.deepcopy(rm.describe_actor_resource_policy(effective))
    if not isinstance(training_cfg, dict):
        return effective

    training_module = str(training_cfg.get("module") or "").strip()
    training_name = str(training_cfg.get("name") or "").strip()
    if training_module == "src.impl.rllib_rl" and training_name == "RLlibRL":
        try:
            from src.impl.rllib_rl import build_rllib_effective_training_view

            view = build_rllib_effective_training_view(training_cfg, env_config=effective.get("environment", {}))
            effective["training"] = view["effective_training_config"]
            effective.setdefault("resolved_runtime", {})
            effective["resolved_runtime"] = copy.deepcopy(view["resolved_runtime"])
            effective["resolved_runtime"]["ray"] = copy.deepcopy(rm.describe_actor_resource_policy(effective))
        except Exception:
            pass
    return effective


def _project_root_from_config(config: Dict[str, Any]) -> Optional[Path]:
    runtime_extensions = config.get("runtime_extensions", {}) if isinstance(config, dict) else {}
    workspaces = runtime_extensions.get("workspaces", []) if isinstance(runtime_extensions, dict) else []
    for workspace in workspaces:
        if not isinstance(workspace, dict):
            continue
        uri = workspace.get("uri") or workspace.get("path")
        if not isinstance(uri, str) or not uri.strip():
            continue
        parsed = urllib.parse.urlparse(uri)
        if parsed.scheme == "file":
            try:
                return Path(urllib.request.url2pathname(parsed.path)).resolve()
            except Exception:
                continue
        if not parsed.scheme:
            candidate = Path(uri).expanduser()
            if candidate.is_absolute():
                return candidate.resolve()
    return None


def _project_relative_path_text(value: Any, project_root: Optional[Path]) -> Any:
    if project_root is None or not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    if "://" in text:
        return value
    try:
        candidate = Path(text).expanduser()
    except Exception:
        return value
    if not candidate.is_absolute():
        return value
    try:
        relative = candidate.resolve().relative_to(project_root)
    except Exception:
        return value
    relative_text = relative.as_posix()
    return "." if relative_text in {"", "."} else f"./{relative_text}"


def _relativize_project_paths(data: Any, project_root: Optional[Path]) -> Any:
    if project_root is None:
        return copy.deepcopy(data)
    if isinstance(data, dict):
        return {str(key): _relativize_project_paths(value, project_root) for key, value in data.items()}
    if isinstance(data, list):
        return [_relativize_project_paths(item, project_root) for item in data]
    return _project_relative_path_text(data, project_root)


def build_experiment_config_record(
    submitted_config: Dict[str, Any],
    *,
    prepared_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    submitted = resolve_config_references(copy.deepcopy(submitted_config))
    prepared = copy.deepcopy(prepared_config) if isinstance(prepared_config, dict) else prepare_runtime_config(submitted_config)
    effective = _materialize_effective_config(prepared)
    project_root = _project_root_from_config(prepared)
    return {
        "submitted_config": _relativize_project_paths(_safe_to_jsonable(submitted), project_root),
        "effective_config": _relativize_project_paths(_safe_to_jsonable(effective), project_root),
        "resolved_runtime": _relativize_project_paths(copy.deepcopy(effective.get("resolved_runtime") or {}), project_root),
    }


def attach_experiment_config_record(result: Dict[str, Any], config_dict: Dict[str, Any]) -> Dict[str, Any]:
    attached = copy.deepcopy(result)
    record = config_dict.get(EXPERIMENT_RECORD_KEY)
    if not isinstance(record, dict):
        record = build_experiment_config_record(config_dict, prepared_config=config_dict)
    attached.update(
        {
            "submitted_config": copy.deepcopy(record.get("submitted_config") or {}),
            "effective_config": copy.deepcopy(record.get("effective_config") or {}),
            "resolved_runtime": copy.deepcopy(record.get("resolved_runtime") or {}),
        }
    )
    return attached


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON 编码器：用于处理 numpy 类型和对象类型。"""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        obj_dict = getattr(obj, "__dict__", None)
        if obj_dict is not None:
            return obj_dict
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)


def to_jsonable(data: Any) -> Any:
    """将复杂对象转为可 JSON 序列化对象。"""
    return json.loads(json.dumps(data, cls=NumpyJSONEncoder))


def _safe_to_jsonable(data: Any) -> Any:
    try:
        return to_jsonable(data)
    except Exception:
        if isinstance(data, dict):
            sanitized = {}
            for key, value in data.items():
                try:
                    sanitized[str(key)] = to_jsonable(value)
                except Exception:
                    sanitized[str(key)] = str(value)
            return sanitized
        return str(data)


def _build_service_logging_config(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """构造服务模式日志配置，避免覆盖 CLI 模式默认日志。"""
    config_copy = copy.deepcopy(config_dict)
    log_cfg = config_copy.setdefault("logging", {})
    log_cfg.setdefault("dir", "./logs")
    log_cfg.setdefault("level", "INFO")
    log_cfg.setdefault("file", "service_framework.log")
    return config_copy


def setup_service_logger(config_dict: Dict[str, Any]) -> logging.Logger:
    """初始化服务日志。"""
    cfg = _build_service_logging_config(config_dict)
    logger = setup_logging(cfg)
    logger.info("[service] logger initialized")
    return logger


def resolve_runtime_model_path(config_dict: Dict[str, Any], model_path: Any) -> str:
    model_path_text = str(model_path or "").strip()
    if not model_path_text:
        raise ValueError("model_path is required")
    if not is_http_url(model_path_text) and not is_object_storage_uri(model_path_text):
        return model_path_text

    resolved_storage = config_dict.get("storage", {}).get("resolved", {})
    cache_dir = resolved_storage.get("download_cache_dir")
    if is_http_url(model_path_text):
        local_path = materialize_http_artifact(model_path_text, cache_dir=cache_dir)
    else:
        local_path = materialize_object_storage_artifact(
            model_path_text,
            storage_cfg=config_dict.get("storage", {}),
            cache_dir=cache_dir,
        )
    if is_directory_bundle(local_path):
        extracted_dir = Path(local_path).with_name(f"{Path(local_path).name}.dir")
        return extract_directory_bundle(local_path, extracted_dir)
    return local_path


def _compose_episode_callbacks(*callbacks: Optional[Callable[[Dict[str, Any]], None]]) -> Optional[Callable[[Dict[str, Any]], None]]:
    valid_callbacks = [cb for cb in callbacks if cb is not None]
    if not valid_callbacks:
        return None

    def _dispatch(info: Dict[str, Any]) -> None:
        for callback in valid_callbacks:
            callback(info)

    return _dispatch


def _step_trace_config(config_dict: Dict[str, Any], task: str) -> Dict[str, Any]:
    logging_cfg = config_dict.get("logging", {}) if isinstance(config_dict.get("logging"), dict) else {}
    merged = copy.deepcopy(logging_cfg.get("step_trace", {})) if isinstance(logging_cfg.get("step_trace"), dict) else {}

    if task in {"train", "evaluate", "train_and_evaluate"}:
        evaluation_cfg = config_dict.get("evaluation", {}) if isinstance(config_dict.get("evaluation"), dict) else {}
        if isinstance(evaluation_cfg.get("step_trace"), dict):
            merged.update(copy.deepcopy(evaluation_cfg.get("step_trace", {})))
    elif task == "run":
        run_cfg = config_dict.get("run", {}) if isinstance(config_dict.get("run"), dict) else {}
        if isinstance(run_cfg.get("step_trace"), dict):
            merged.update(copy.deepcopy(run_cfg.get("step_trace", {})))
    return merged


def _default_step_trace_path(config_dict: Dict[str, Any], task: str) -> Optional[Path]:
    resolved_storage = config_dict.get("storage", {}).get("resolved", {})
    if task in {"train", "evaluate", "train_and_evaluate"}:
        configured_output_dir = config_dict.get("evaluation", {}).get("output_dir")
        if configured_output_dir:
            return Path(str(configured_output_dir)).expanduser() / "evaluation_steps.jsonl"
        resolved_path = resolved_storage.get("evaluation_step_trace_path")
        if resolved_path:
            return Path(str(resolved_path)).expanduser()
        return Path("./evaluation/evaluation_steps.jsonl")

    if task == "run":
        logging_dir = config_dict.get("logging", {}).get("dir")
        if logging_dir:
            return Path(str(logging_dir)).expanduser() / "run_steps.jsonl"
        return Path("./logs/run_steps.jsonl")
    return None


class StepTraceRecorder:
    def __init__(
        self,
        config_dict: Dict[str, Any],
        *,
        task: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> None:
        self.config_dict = config_dict
        self.task = str(task or config_dict.get("task", "evaluate")).strip().lower()
        self.job_id = str(job_id or config_dict.get("job_id") or "")
        self.dt = float(config_dict.get("environment", {}).get("dt", 1.0))
        self.options = _step_trace_config(config_dict, self.task)
        self.hooks = resolve_config_references(copy.deepcopy(self.options.get("hooks", [])))
        self.include_hook_results = bool(self.options.get("include_hook_results", False))
        self.enabled = bool(self.options.get("enabled", False))
        configured_path = self.options.get("path")
        default_path = _default_step_trace_path(config_dict, self.task)
        self.path = (
            Path(str(configured_path)).expanduser()
            if configured_path not in {None, False, ""}
            else default_path
        )
        self._fp = None

        self.include_observation = bool(self.options.get("include_observation", False))
        self.include_action = bool(self.options.get("include_action", True))
        self.include_info = bool(self.options.get("include_info", True))
        self.include_frame = bool(self.options.get("include_frame", False))
        self._hook_service = None
        self.records_written = 0

        if self.enabled and self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.path.open("a", encoding="utf-8")
            if self.hooks:
                from src.application.services.hook_service import HookService

                self._hook_service = HookService()

    @property
    def output_path(self) -> Optional[str]:
        if self.path is None:
            return None
        return self.path.expanduser().resolve().as_posix()

    def publish_step(self, info: Dict[str, Any]) -> None:
        if not self.enabled or self._fp is None:
            return

        step = int(info.get("step", 0))
        episode = int(info.get("episode", 0))
        reward_value = info.get("reward")
        if isinstance(reward_value, np.ndarray):
            reward_value = float(reward_value.flatten()[0]) if reward_value.size > 0 else 0.0
        elif reward_value is not None:
            try:
                reward_value = float(reward_value)
            except Exception:
                reward_value = _safe_to_jsonable(reward_value)

        payload: Dict[str, Any] = {
            "jobId": self.job_id,
            "task": self.task,
            "episode": episode,
            "step": step,
            "simTime": float(step * self.dt),
            "reward": reward_value,
            "done": bool(info.get("done", False)),
        }
        if self.include_observation:
            payload["observation"] = _safe_to_jsonable(info.get("observation"))
        if self.include_action:
            payload["action"] = _safe_to_jsonable(info.get("action"))
        if self.include_info:
            payload["info"] = _safe_to_jsonable(info.get("info"))
        if self.include_frame:
            payload["frame"] = build_step_frame(
                job_id=self.job_id,
                episode=episode,
                step=step,
                sim_time=float(step * self.dt),
                obs=info.get("observation"),
                reward=info.get("reward"),
                done=bool(info.get("done", False)),
                info=info.get("info"),
                action=info.get("action"),
                env_config=self.config_dict.get("environment", {}),
            )

        if self._hook_service is not None and self.hooks:
            hook_event = {
                "name": f"{self.task}_step",
                "job_id": self.job_id,
                "task": self.task,
                "payload": copy.deepcopy(payload),
                "context": {
                    "environment": copy.deepcopy(self.config_dict.get("environment", {})),
                    "config": copy.deepcopy(self.config_dict),
                },
            }
            hook_result = self._hook_service.dispatch_event(hook_event, hooks=self.hooks)
            transformed = hook_result.get("event_after", {})
            if isinstance(transformed, dict) and isinstance(transformed.get("payload"), dict):
                payload = transformed["payload"]
            if self.include_hook_results:
                payload["_hook_results"] = hook_result.get("results", [])

        self._fp.write(json.dumps(payload, ensure_ascii=False, cls=NumpyJSONEncoder))
        self._fp.write("\n")
        self._fp.flush()
        self.records_written += 1

    def summary(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "path": self.output_path,
            "records": int(self.records_written),
            "include_observation": bool(self.include_observation),
            "include_action": bool(self.include_action),
            "include_info": bool(self.include_info),
            "include_frame": bool(self.include_frame),
            "hook_count": len(self.hooks) if isinstance(self.hooks, list) else 0,
        }

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            finally:
                self._fp = None


class EvaluateRedisReporter:
    """Publish structured evaluation lifecycle/step events into Redis Stream."""

    def __init__(
        self,
        config_dict: Dict[str, Any],
        logger: logging.Logger,
        *,
        job_id: Optional[str] = None,
        task: Optional[str] = None,
    ) -> None:
        self.config_dict = config_dict
        self.logger = logger
        self.publisher = create_redis_publisher_from_config(config_dict)
        self.job_id = str(
            job_id
            or config_dict.get("job_id")
            or f"sync-{str(task or config_dict.get('task', 'evaluate')).lower()}-{uuid.uuid4().hex[:12]}"
        )
        self.task = str(task or config_dict.get("task", "evaluate")).strip().lower()
        self.dt = float(config_dict.get("environment", {}).get("dt", 1.0))
        self.seq = 0
        self._episode_rewards: Dict[int, float] = {}
        self._episode_lengths: Dict[int, int] = {}
        self._episode_summaries: Dict[int, Dict[str, Any]] = {}

    @property
    def enabled(self) -> bool:
        return self.publisher is not None

    def _publish(self, event_type: str, payload: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        event = build_event(
            event_type=event_type,
            job_id=self.job_id,
            task=self.task,
            seq=self.seq,
            payload=_safe_to_jsonable(payload),
        )
        self.seq += 1
        self.publisher.publish(event)

    def publish_started(self, *, model_path: Optional[str], n_episodes: int) -> None:
        self._publish(
            "evaluate_started",
            {
                "schemaVersion": 1,
                "jobId": self.job_id,
                "task": self.task,
                "numEpisodes": int(n_episodes),
                "modelPath": model_path,
                "dt": self.dt,
                "environment": {
                    "module": self.config_dict.get("environment", {}).get("module"),
                    "class": self.config_dict.get("environment", {}).get("class"),
                    "trainingAgentKey": self.config_dict.get("environment", {}).get("training_agent_key"),
                },
            },
        )

    def publish_step(self, info: Dict[str, Any]) -> None:
        reward_value = info.get("reward")
        if isinstance(reward_value, np.ndarray):
            step_reward = float(reward_value.flatten()[0]) if reward_value.size > 0 else 0.0
        else:
            try:
                step_reward = float(reward_value)
            except Exception:
                step_reward = 0.0

        episode = int(info.get("episode", 0))
        step = int(info.get("step", 0))
        done = bool(info.get("done", False))

        self._episode_rewards[episode] = self._episode_rewards.get(episode, 0.0) + step_reward
        self._episode_lengths[episode] = step

        frame = build_step_frame(
            job_id=self.job_id,
            episode=episode,
            step=step,
            sim_time=step * self.dt,
            obs=info.get("observation"),
            reward=info.get("reward"),
            done=done,
            info=info.get("info"),
            action=info.get("action"),
            env_config=self.config_dict.get("environment", {}),
        )

        self._publish(
            "evaluate_step",
            {
                "schemaVersion": 1,
                "jobId": self.job_id,
                "task": self.task,
                "episode": episode,
                "step": step,
                "simTime": float(frame.get("simTime", step * self.dt)),
                "stepReward": step_reward,
                "episodeReward": float(self._episode_rewards[episode]),
                "done": done,
                "frame": frame,
            },
        )

        if done:
            summary = {
                "schemaVersion": 1,
                "jobId": self.job_id,
                "task": self.task,
                "episode": episode,
                "episodeReward": float(self._episode_rewards[episode]),
                "episodeLength": int(self._episode_lengths[episode]),
                "lastFrame": frame,
            }
            self._episode_summaries[episode] = summary
            self._publish("evaluate_episode_completed", summary)

    def publish_completed(self, result: Dict[str, Any]) -> None:
        ordered_summaries = [self._episode_summaries[key] for key in sorted(self._episode_summaries)]
        self._publish(
            "evaluate_completed",
            {
                "schemaVersion": 1,
                "jobId": self.job_id,
                "task": self.task,
                "episodeCount": len(ordered_summaries),
                "episodes": ordered_summaries,
                "result": result,
            },
        )

    def publish_failed(self, exc: Exception) -> None:
        self._publish(
            "evaluate_failed",
            {
                "schemaVersion": 1,
                "jobId": self.job_id,
                "task": self.task,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            },
        )


def ensure_ray_initialized(config_dict: Dict[str, Any], logger: logging.Logger) -> Dict[str, Any]:
    """
    服务模式 Ray 初始化（仅初始化一次并复用）。

    返回值包含当前连接状态，便于接口层观察运行行为。
    """
    global _RAY_INITIALIZED, _RAY_ADDRESS

    ray_address = config_dict.get("ray", {}).get("address")
    init_config = config_dict if ray_address else None
    print(f"Ray address from config: {ray_address}")

    with _RAY_INIT_LOCK:
        if ray.is_initialized():
            if _RAY_INITIALIZED and _RAY_ADDRESS not in {None, ray_address} and ray_address not in {None, _RAY_ADDRESS}:
                logger.warning(
                    "[service] ray is already initialized with address=%s; ignoring requested address=%s and reusing the current connection",
                    _RAY_ADDRESS,
                    ray_address,
                )
            _RAY_INITIALIZED = True
            if _RAY_ADDRESS is None and ray_address is not None:
                _RAY_ADDRESS = ray_address
            return {"initialized": True, "reused": True, "address": _RAY_ADDRESS}

        if _RAY_INITIALIZED and ray.is_initialized():
            # 已初始化且地址一致，直接复用
            if _RAY_ADDRESS == ray_address:
                return {"initialized": True, "reused": True, "address": _RAY_ADDRESS}

            # 地址变化：允许触发一次重连，仍是服务级复用，不是请求级 init/shutdown
            logger.warning(
                "[service] ray address changed from %s to %s, re-initializing connection",
                _RAY_ADDRESS,
                ray_address,
            )

        rm.init_ray_connect(ray_address=ray_address, config=init_config)
        _RAY_INITIALIZED = True
        _RAY_ADDRESS = ray_address

        logger.info("[service] ray initialized, address=%s", _RAY_ADDRESS)
        return {"initialized": True, "reused": False, "address": _RAY_ADDRESS}


def run_training_service(config_dict: Dict[str, Any], logger: logging.Logger) -> Dict[str, Any]:
    """
    训练任务入口（服务模式）。

    与原 entry.py 的训练逻辑保持一致：
    1. 创建 TrainingCoordinator
    2. build_env
    3. 添加 callback
    4. train -> evaluate -> save_model
    """
    logger.info("[service] training task started")
    start_time = time.time()

    env_config = config_dict.get("environment", {})
    training_config = config_dict.get("training", {})
    service_cfg = config_dict.get("service", {})
    log_stage = bool(service_cfg.get("log_stage", True))

    if log_stage:
        logger.info("[service] stage=coordinator_init")

    coordinator = TrainingCoordinator(config_dict)

    runtime_extensions = config_dict.get("runtime_extensions", {}) if isinstance(config_dict, dict) else {}
    has_runtime_workspaces = bool(
        runtime_extensions.get("resolved_workspaces") or runtime_extensions.get("workspaces")
    )
    if bool(service_cfg.get("disable_train_runtime_env", True)) and not has_runtime_workspaces:
        # init_ray_connect 已经把代码包和依赖同步到集群，训练远程任务无需再次声明runtime_env
        TrainingCoordinator.runtime_env = {}
        if log_stage:
            logger.info("[service] stage=runtime_env_bypass enabled")

    if log_stage:
        logger.info("[service] stage=build_env start")
    coordinator.build_env(env_config)
    if log_stage:
        logger.info("[service] stage=build_env done")

    if training_config.get("tensorboard_log"):
        coordinator.add_callback(TensorboardCallback())

    save_freq = training_config.get("save_freq", 10000)
    checkpoint_dir = training_config.get("checkpoint_dir", "./checkpoints")
    coordinator.add_callback(CheckpointCallback(save_freq, checkpoint_dir))

    if log_stage:
        logger.info(
            "[service] stage=train start total_timesteps=%s num_envs=%s",
            training_config.get("total_timesteps"),
            training_config.get("num_envs", training_config.get("n_envs")),
        )
    step_trace_recorder = StepTraceRecorder(config_dict, task=str(config_dict.get("task", "train")))
    try:
        train_success = coordinator.train()
        if log_stage:
            logger.info("[service] stage=train done")

        evaluation_results = None
        if train_success and config_dict.get("evaluate_after_training", True):
            n_episodes = int(
                config_dict.get("evaluation", {}).get(
                    "num_episodes",
                    training_config.get("n_eval_episodes", 10),
                )
            )
            model_path = (Path(checkpoint_dir) / "model.zip").as_posix()
            redis_reporter = EvaluateRedisReporter(config_dict, logger, task=str(config_dict.get("task", "train")))
            redis_reporter.publish_started(model_path=model_path, n_episodes=n_episodes)
            combined_callback = _compose_episode_callbacks(
                step_trace_recorder.publish_step if step_trace_recorder.enabled else None,
                redis_reporter.publish_step if redis_reporter.enabled else None,
            )
            try:
                evaluation_results = coordinator.evaluate(
                    n_episodes=n_episodes,
                    episode_callback=combined_callback,
                )
                if hasattr(coordinator, "log_evaluation_metrics"):
                    coordinator.log_evaluation_metrics(evaluation_results, prefix="eval", as_series=False)
                redis_reporter.publish_completed(normalize_evaluation_result(evaluation_results, config_dict))
            except Exception as exc:
                redis_reporter.publish_failed(exc)
                raise
            logger.info("[service] evaluation completed")

        coordinator.save_model()
        model_path = (Path(checkpoint_dir) / "model.zip").as_posix()

        duration_seconds = round(time.time() - start_time, 3)
        evaluation_output_path = (
            evaluation_results.get("output_path")
            if isinstance(evaluation_results, dict) and evaluation_results.get("output_path")
            else None
        )
        tensorboard_path = coordinator.tensorboard_path() if hasattr(coordinator, "tensorboard_path") else None
        if tensorboard_path and not Path(tensorboard_path).exists():
            tensorboard_path = None
        step_trace_path = step_trace_recorder.output_path
        if step_trace_path and not Path(step_trace_path).exists():
            step_trace_path = None
        step_trace_summary = step_trace_recorder.summary()
        step_trace_summary["path"] = step_trace_path
        result = {
            "train_success": bool(train_success),
            "checkpoint_path": model_path,
            "model_path": model_path,
            "evaluation_results": to_jsonable(evaluation_results) if evaluation_results is not None else None,
            "output_path": evaluation_output_path,
            "tensorboard_path": tensorboard_path,
            "training_history_path": coordinator.training_history_path() if hasattr(coordinator, "training_history_path") else None,
            "step_trace_path": step_trace_path,
            "step_trace": step_trace_summary,
            "duration_seconds": duration_seconds,
        }
        result = attach_experiment_config_record(result, config_dict)
        result = maybe_export_job_data_to_tensorboard(config_dict, result, logger=logger)
        result = persist_artifact_index(config_dict, result)
        logger.info("[service] training task completed in %ss", duration_seconds)
        return result
    finally:
        step_trace_recorder.close()
        coordinator.close()


def normalize_evaluation_result(raw_result: Any, config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    标准化评估结果，向 Java 端输出稳定 JSON 结构。

    统一字段：
    - success
    - num_episodes
    - mean_reward
    - episode_rewards
    - mean_episode_length
    - episode_lengths
    - success_rate
    - win_rate
    - metrics
    - raw
    """
    raw_json = to_jsonable(raw_result)
    eval_cfg = config_dict.get("evaluation", {})
    default_num_episodes = int(
        eval_cfg.get("num_episodes", config_dict.get("training", {}).get("n_eval_episodes", 10))
    )

    if isinstance(raw_json, dict):
        episode_rewards = raw_json.get("episode_rewards") or raw_json.get("rewards") or []
        episode_lengths = raw_json.get("episode_lengths") or raw_json.get("lengths") or []
        episode_successes = raw_json.get("episode_successes") or []

        episode_rewards = [float(x) for x in episode_rewards] if isinstance(episode_rewards, list) else []
        episode_lengths = [float(x) for x in episode_lengths] if isinstance(episode_lengths, list) else []
        episode_successes = [bool(x) for x in episode_successes] if isinstance(episode_successes, list) else []

        mean_reward = raw_json.get("mean_reward")
        if mean_reward is None and episode_rewards:
            mean_reward = float(np.mean(episode_rewards))

        mean_episode_length = raw_json.get("mean_episode_length")
        if mean_episode_length is None:
            mean_episode_length = raw_json.get("mean_length")
        if mean_episode_length is None and episode_lengths:
            mean_episode_length = float(np.mean(episode_lengths))

        num_episodes = raw_json.get("num_episodes")
        if num_episodes is None:
            num_episodes = len(episode_rewards) if episode_rewards else default_num_episodes

        success_rate = raw_json.get("success_rate")
        win_rate = raw_json.get("win_rate")

        metrics = {
            "std_reward": raw_json.get("std_reward"),
            "std_episode_length": raw_json.get("std_episode_length", raw_json.get("std_length")),
        }
        # 附加项目中已有且可序列化的扩展指标
        for key in ["max_reward", "min_reward", "success_count", "win_count"]:
            if key in raw_json:
                metrics[key] = raw_json.get(key)
        if "success_count" not in metrics and episode_successes:
            metrics["success_count"] = int(sum(1 for value in episode_successes if value))
        if "win_count" not in metrics and episode_successes:
            metrics["win_count"] = int(sum(1 for value in episode_successes if value))

        return {
            "success": True,
            "num_episodes": int(num_episodes),
            "mean_reward": float(mean_reward) if mean_reward is not None else 0.0,
            "episode_rewards": episode_rewards,
            "mean_episode_length": float(mean_episode_length) if mean_episode_length is not None else 0.0,
            "episode_lengths": episode_lengths,
            "episode_successes": episode_successes,
            "success_rate": float(success_rate) if success_rate is not None else None,
            "win_rate": float(win_rate) if win_rate is not None else None,
            "metrics": metrics,
            "raw": raw_json,
        }

    # 非 dict 返回兜底
    return {
        "success": True,
        "num_episodes": default_num_episodes,
        "mean_reward": 0.0,
        "episode_rewards": [],
        "mean_episode_length": 0.0,
        "episode_lengths": [],
        "episode_successes": [],
        "success_rate": None,
        "win_rate": None,
        "metrics": {},
        "raw": raw_json,
    }


def run_evaluate_service(
    config_dict: Dict[str, Any],
    logger: logging.Logger,
    episode_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    评估任务入口（服务模式）。

    流程：
    1. 构建环境
    2. 构建算法
    3. 加载模型
    4. 执行 coordinator.evaluate
    5. 标准化并返回结果
    """
    logger.info("[service] evaluate task started")
    start_time = time.time()

    env_config = config_dict.get("environment", {})
    training_config = config_dict.get("training", {})
    eval_cfg = config_dict.get("evaluation", {})
    service_cfg = config_dict.get("service", {})

    model_path = config_dict.get("model_path") or training_config.get("model_path")
    if not model_path:
        checkpoint_dir = training_config.get("checkpoint_dir", "./checkpoints")
        model_path = os.path.join(checkpoint_dir, "model.zip")
    resolved_model_path = resolve_runtime_model_path(config_dict, model_path)
    if not os.path.exists(resolved_model_path):
        raise FileNotFoundError(f"model file not found: {resolved_model_path}")

    coordinator = TrainingCoordinator(config_dict)

    runtime_extensions = config_dict.get("runtime_extensions", {}) if isinstance(config_dict, dict) else {}
    has_runtime_workspaces = bool(
        runtime_extensions.get("resolved_workspaces") or runtime_extensions.get("workspaces")
    )
    if bool(service_cfg.get("disable_train_runtime_env", True)) and not has_runtime_workspaces:
        TrainingCoordinator.runtime_env = {}

    coordinator.build_env(env_config)
    coordinator.algorithm = build_algorithm(training_config, coordinator.env)
    coordinator.load_model(resolved_model_path)

    n_episodes = int(eval_cfg.get("num_episodes", training_config.get("n_eval_episodes", 10)))
    redis_reporter = EvaluateRedisReporter(config_dict, logger, task=str(config_dict.get("task", "evaluate")))
    step_trace_recorder = StepTraceRecorder(config_dict, task=str(config_dict.get("task", "evaluate")))
    redis_reporter.publish_started(model_path=model_path, n_episodes=n_episodes)
    combined_callback = _compose_episode_callbacks(
        episode_callback,
        step_trace_recorder.publish_step if step_trace_recorder.enabled else None,
        redis_reporter.publish_step if redis_reporter.enabled else None,
    )

    try:
        raw_result = coordinator.evaluate(n_episodes=n_episodes, episode_callback=combined_callback)
        normalized_result = normalize_evaluation_result(raw_result, config_dict)
        if hasattr(coordinator, "log_evaluation_metrics"):
            coordinator.log_evaluation_metrics(normalized_result, step=0, prefix="eval", as_series=False)
    except Exception as exc:
        redis_reporter.publish_failed(exc)
        raise
    finally:
        step_trace_recorder.close()
        coordinator.close()

    step_trace_path = step_trace_recorder.output_path
    if step_trace_path and not Path(step_trace_path).exists():
        step_trace_path = None
    step_trace_summary = step_trace_recorder.summary()
    step_trace_summary["path"] = step_trace_path
    normalized_result["step_trace"] = step_trace_summary

    output_dir = eval_cfg.get("output_dir", "./evaluation")
    output_path = None
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        output_path = os.path.join(output_dir, "evaluation_results.json")
        with open(output_path, "w", encoding="utf-8") as fp:
            json.dump(normalized_result, fp, indent=2, cls=NumpyJSONEncoder)

    duration_seconds = round(time.time() - start_time, 3)
    tensorboard_path = coordinator.tensorboard_path() if hasattr(coordinator, "tensorboard_path") else None
    if tensorboard_path and not Path(tensorboard_path).exists():
        tensorboard_path = None
    result = {
        **normalized_result,
        "model_path": model_path,
        "resolved_model_path": resolved_model_path,
        "duration_seconds": duration_seconds,
        "output_path": output_path,
        "tensorboard_path": tensorboard_path,
        "step_trace_path": step_trace_path,
        "step_trace": step_trace_summary,
    }
    result = attach_experiment_config_record(result, config_dict)
    result = maybe_export_job_data_to_tensorboard(config_dict, result, logger=logger)
    result = persist_artifact_index(config_dict, result)
    redis_reporter.publish_completed(result)
    logger.info("[service] evaluate task completed in %ss", duration_seconds)
    return result


def _to_float_list(value: Any, start: int, end: int) -> list:
    try:
        arr = np.asarray(value).flatten()
        return [float(x) for x in arr[start:end].tolist()]
    except Exception:
        return []


def build_step_frame(
    job_id: str,
    episode: int,
    step: int,
    sim_time: float,
    obs: Any,
    reward: Any,
    done: bool,
    info: Any,
    action: Any,
    env_config: Dict[str, Any],
) -> Dict[str, Any]:
    """构造前端可视化友好的轻量帧数据。"""
    agent_id = env_config.get("training_agent_key", "agent_0")
    team = "red" if str(agent_id).startswith("red") else ("blue" if str(agent_id).startswith("blue") else "unknown")

    obs_vec = obs
    if isinstance(obs, np.ndarray) and obs.ndim >= 2:
        obs_vec = obs[0]

    reward_val = reward
    if isinstance(reward, np.ndarray):
        reward_val = float(reward.flatten()[0]) if reward.size > 0 else 0.0

    action_val = action
    if isinstance(action, np.ndarray):
        action_val = action.tolist()

    frame = {
        "jobId": job_id,
        "episode": int(episode),
        "step": int(step),
        "simTime": float(sim_time),
        "done": bool(done),
        "status": "done" if done else "running",
        "reward": float(reward_val) if reward_val is not None else None,
        "agents": [
            {
                "id": str(agent_id),
                "team": team,
                "position": _to_float_list(obs_vec, 0, 3),
                "velocity": _to_float_list(obs_vec, 3, 6),
                "attitude": [],
                "action": action_val if isinstance(action_val, (list, dict)) else [float(action_val)] if action_val is not None else [],
                "alive": not bool(done),
            }
        ],
        "events": [],
    }

    # 附带简化info，避免前端拿不到任何上下文
    if info is not None:
        frame["info"] = to_jsonable(info)
    return frame


def run_inference_service(
    config_dict: Dict[str, Any],
    logger: logging.Logger,
    job_id: Optional[str] = None,
    frame_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """运行/推理任务：加载模型并按 step 产出可视化帧。"""
    logger.info("[service] run task started")
    start_time = time.time()

    env_config = config_dict.get("environment", {})
    training_config = config_dict.get("training", {})
    run_cfg = config_dict.get("run", {})
    service_cfg = config_dict.get("service", {})

    model_path = config_dict.get("model_path") or training_config.get("model_path")
    if not model_path:
        checkpoint_dir = training_config.get("checkpoint_dir", "./checkpoints")
        model_path = os.path.join(checkpoint_dir, "model.zip")
    if not model_path:
        raise ValueError("model_path is required for run task")
    resolved_model_path = resolve_runtime_model_path(config_dict, model_path)
    if not os.path.exists(resolved_model_path):
        raise FileNotFoundError(f"model file not found: {resolved_model_path}")

    coordinator = TrainingCoordinator(config_dict)

    runtime_extensions = config_dict.get("runtime_extensions", {}) if isinstance(config_dict, dict) else {}
    has_runtime_workspaces = bool(
        runtime_extensions.get("resolved_workspaces") or runtime_extensions.get("workspaces")
    )
    if bool(service_cfg.get("disable_train_runtime_env", True)) and not has_runtime_workspaces:
        TrainingCoordinator.runtime_env = {}

    coordinator.build_env(env_config)
    coordinator.algorithm = build_algorithm(training_config, coordinator.env)
    coordinator.load_model(resolved_model_path)

    max_steps = int(run_cfg.get("max_steps", 1000))
    deterministic = bool(run_cfg.get("deterministic", True))

    obs = coordinator.env.reset(auto_reset=False)
    n_envs = int(getattr(coordinator.env, "num_envs", training_config.get("num_envs", 1)))
    done_flags = np.array([False] * max(1, n_envs))

    frame_count = 0
    episode = 1
    dt = float(env_config.get("dt", 1.0))
    run_job_id = job_id or "run-unknown"

    for step in range(1, max_steps + 1):
        action = coordinator.algorithm.predict(observations=obs, deterministic=deterministic)
        step_result = coordinator.env.step(action)
        if isinstance(step_result, tuple) and len(step_result) == 5:
            obs, reward, terminated, truncated, info = step_result
            _done = bool(terminated or truncated)
        elif isinstance(step_result, tuple) and len(step_result) == 4:
            obs, reward, _done, info = step_result
        else:
            raise ValueError(f"unexpected step result in run service: {type(step_result)!r}")

        # 兼容 bool / dict / ndarray 的 done 结构
        if isinstance(_done, np.ndarray):
            done_flags = _done
        elif isinstance(_done, (list, tuple)):
            normalized_done = []
            for item in _done:
                if isinstance(item, dict):
                    normalized_done.append(all(bool(v) for v in item.values()))
                else:
                    normalized_done.append(bool(item))
            done_flags = np.array(normalized_done)
        elif isinstance(_done, dict):
            done_flags = np.array([all(bool(v) for v in _done.values())])
        else:
            done_flags = np.array([bool(_done)])

        done_all = bool(done_flags.all())

        info0 = info[0] if isinstance(info, list) and info else info
        frame = build_step_frame(
            job_id=run_job_id,
            episode=episode,
            step=step,
            sim_time=step * dt,
            obs=obs,
            reward=reward,
            done=done_all,
            info=info0,
            action=action,
            env_config=env_config,
        )

        frame_count += 1
        if frame_callback is not None:
            frame_callback(frame)

        if done_all:
            break

    duration_seconds = round(time.time() - start_time, 3)
    result = {
        "run_success": True,
        "frame_count": frame_count,
        "duration_seconds": duration_seconds,
        "model_path": model_path,
        "resolved_model_path": resolved_model_path,
    }
    result = attach_experiment_config_record(result, config_dict)
    logger.info("[service] run task completed in %ss", duration_seconds)
    return result


def dispatch_task(
    config_dict: Dict[str, Any],
    logger: logging.Logger,
    evaluate_episode_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """按 task 分发任务。"""
    task = str(config_dict.get("task", "train")).strip().lower()
    handler_config = config_dict.get("service", {}).get("task_handlers", {}).get(task)
    if not isinstance(handler_config, dict):
        raise ValueError(f"Unsupported task in service mode: {task}. No configured handler found.")
    return call_component(
        handler_config,
        config_dict=config_dict,
        logger=logger,
        evaluate_episode_callback=evaluate_episode_callback,
    )


def _should_delegate_remote_sync_task(config_dict: Dict[str, Any]) -> bool:
    ray_address = str(config_dict.get("ray", {}).get("address") or "")
    if not ray_address.startswith("ray://"):
        return False

    service_cfg = config_dict.get("service", {})
    if "delegate_remote_sync_task" in service_cfg:
        return bool(service_cfg.get("delegate_remote_sync_task"))

    # Remote Ray client connections should execute sync tasks on the cluster by default.
    # Otherwise the local service process may try to build RLlib algorithms directly over
    # the Ray client connection, while inner rollout workers miss the execution runtime_env.
    return True


def _should_delegate_sync_task(config_dict: Dict[str, Any]) -> bool:
    if _should_delegate_remote_sync_task(config_dict):
        return True
    ray_address = str(config_dict.get("ray", {}).get("address") or "").strip()
    if not ray_address:
        return False
    return threading.current_thread() is not threading.main_thread()

def run_config(
    config_dict: Dict[str, Any],
    evaluate_episode_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    服务化统一入口：接收 JSON 解析后的 dict，执行一次任务。

    注意：
    - 不使用 Hydra
    - 不在请求结束后关闭 Ray
    - 返回结构化结果，便于 HTTP 层直接输出
    """
    if not isinstance(config_dict, dict):
        raise TypeError("config_dict must be a dict")

    submitted_config = copy.deepcopy(config_dict)
    config_dict = prepare_runtime_config(config_dict)
    experiment_record = build_experiment_config_record(submitted_config, prepared_config=config_dict)
    config_dict[EXPERIMENT_RECORD_KEY] = copy.deepcopy(experiment_record)

    logger = setup_service_logger(config_dict)
    ray_info = ensure_ray_initialized(config_dict, logger)
    if _should_delegate_sync_task(config_dict):
        remote_task = ray.remote(run_remote_service_task).options(runtime_env=rm.build_task_runtime_env(config_dict))
        task_result = ray.get(remote_task.remote(config_dict))
    else:
        task_result = dispatch_task(config_dict, logger, evaluate_episode_callback=evaluate_episode_callback)

    return {
        "mode": "service",
        "task": str(config_dict.get("task", "train")),
        "ray": ray_info,
        "result": task_result,
        "submitted_config": copy.deepcopy(experiment_record["submitted_config"]),
        "effective_config": copy.deepcopy(experiment_record["effective_config"]),
        "resolved_runtime": copy.deepcopy(experiment_record["resolved_runtime"]),
    }
