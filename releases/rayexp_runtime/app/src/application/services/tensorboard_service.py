from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from src.http_file_storage import extract_directory_bundle, is_directory_bundle, is_http_url, materialize_http_artifact


def _resolve_summary_writer():
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore

        return SummaryWriter
    except Exception:
        try:
            from tensorboardX import SummaryWriter  # type: ignore

            return SummaryWriter
        except Exception:
            return None


def _event_files_exist(log_dir: Path) -> bool:
    return any(log_dir.glob("events.out.tfevents.*"))


def _coerce_positive_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def resolve_tensorboard_event_dir(config: Dict[str, Any], result: Optional[Dict[str, Any]] = None) -> Optional[Path]:
    logging_cfg = config.get("logging", {}) if isinstance(config.get("logging"), dict) else {}
    export_cfg = logging_cfg.get("tensorboard_export", {}) if isinstance(logging_cfg.get("tensorboard_export"), dict) else {}
    explicit = export_cfg.get("event_dir")
    if explicit not in {None, False, ""}:
        return Path(str(explicit)).expanduser().resolve()

    if isinstance(result, dict):
        existing = result.get("tensorboard_path")
        if existing not in {None, False, ""}:
            return Path(str(existing)).expanduser().resolve()

    resolved_storage = config.get("storage", {}).get("resolved", {}) if isinstance(config.get("storage"), dict) else {}
    storage_dir = resolved_storage.get("tensorboard_dir")
    if storage_dir not in {None, False, ""}:
        return Path(str(storage_dir)).expanduser().resolve()

    training_cfg = config.get("training", {}) if isinstance(config.get("training"), dict) else {}
    configured = training_cfg.get("tensorboard_log")
    if configured in {None, False, ""}:
        return None
    if configured is True:
        return (Path(str(training_cfg.get("log_dir", "./logs"))).expanduser() / "tensorboard").resolve()
    return Path(str(configured)).expanduser().resolve()


def _safe_read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_read_text(path: Path, *, max_chars: int) -> Optional[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def _write_scalar(writer: Any, tag: str, value: Any, step: int) -> None:
    if writer is None or value is None:
        return
    try:
        writer.add_scalar(tag, float(value), int(step))
    except Exception:
        return


def _write_text(writer: Any, tag: str, value: Optional[str], step: int) -> None:
    if writer is None or not value:
        return
    try:
        writer.add_text(tag, value, int(step))
    except Exception:
        return


def _write_json_text(writer: Any, tag: str, value: Any, step: int) -> None:
    if writer is None or value is None or value == "" or value == {}:
        return
    try:
        payload = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    except Exception:
        payload = str(value)
    _write_text(writer, tag, payload, step)


def maybe_export_job_data_to_tensorboard(config: Dict[str, Any], result: Dict[str, Any], logger: Any = None) -> Dict[str, Any]:
    logging_cfg = config.get("logging", {}) if isinstance(config.get("logging"), dict) else {}
    export_cfg = logging_cfg.get("tensorboard_export", {}) if isinstance(logging_cfg.get("tensorboard_export"), dict) else {}
    if not bool(export_cfg.get("enabled", False)):
        return result

    SummaryWriter = _resolve_summary_writer()
    if SummaryWriter is None:
        if logger is not None:
            logger.warning("TensorBoard export skipped because SummaryWriter is unavailable")
        return result

    resolved_storage = config.get("storage", {}).get("resolved", {}) if isinstance(config.get("storage"), dict) else {}
    event_dir = resolve_tensorboard_event_dir(config, result=result)
    if event_dir is None:
        return result
    event_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=event_dir.as_posix())

    include_training_history = bool(export_cfg.get("include_training_history", True))
    include_evaluation_results = bool(export_cfg.get("include_evaluation_results", True))
    include_episode_rewards = bool(export_cfg.get("include_episode_rewards", True))
    include_episode_lengths = bool(export_cfg.get("include_episode_lengths", True))
    include_episode_successes = bool(export_cfg.get("include_episode_successes", True))
    include_evaluation_metrics = bool(export_cfg.get("include_evaluation_metrics", True))
    include_text_logs = bool(export_cfg.get("include_text_logs", True))
    max_text_chars = int(export_cfg.get("max_text_chars", 12000))
    max_episode_points = _coerce_positive_int(export_cfg.get("max_episode_points"))

    if include_training_history:
        training_history_path = result.get("training_history_path")
        history_path = Path(str(training_history_path)).expanduser().resolve() if training_history_path else None
        if history_path and history_path.is_file():
            history = _safe_read_json(history_path)
            if isinstance(history, list):
                for index, row in enumerate(history, start=1):
                    if not isinstance(row, dict):
                        continue
                    step = int(row.get("iteration", index))
                    for key in [
                        "train_reward_mean",
                        "train_reward_min",
                        "train_reward_max",
                        "train_length_mean",
                        "episodes_this_iter",
                        "num_env_steps_sampled_lifetime",
                        "entropy",
                        "entropy_coeff",
                        "kl",
                        "grad_gnorm",
                        "policy_loss",
                        "vf_loss",
                        "vf_explained_var",
                        "lr",
                    ]:
                        _write_scalar(writer, f"import/train/{key}", row.get(key), step)

    if include_evaluation_results:
        evaluation = result.get("evaluation_results") if isinstance(result.get("evaluation_results"), dict) else None
        if evaluation is None and result.get("output_path"):
            output_path = Path(str(result.get("output_path"))).expanduser().resolve()
            loaded = _safe_read_json(output_path) if output_path.is_file() else None
            evaluation = loaded if isinstance(loaded, dict) else None
        if isinstance(evaluation, dict):
            step = int(result.get("completed_iterations") or result.get("total_iterations") or 0)
            summary_payload = {
                "mean_reward": evaluation.get("mean_reward"),
                "mean_episode_length": evaluation.get("mean_episode_length", evaluation.get("mean_length")),
                "success_rate": evaluation.get("success_rate"),
                "win_rate": evaluation.get("win_rate"),
                "num_episodes": evaluation.get("num_episodes"),
                "step_trace": result.get("step_trace"),
            }
            _write_json_text(writer, "import/eval/summary", summary_payload, step)

            if include_evaluation_metrics:
                metrics = evaluation.get("metrics") if isinstance(evaluation.get("metrics"), dict) else {}
                scalar_map = {
                    "import/eval/mean_reward": evaluation.get("mean_reward"),
                    "import/eval/mean_episode_length": evaluation.get("mean_episode_length", evaluation.get("mean_length")),
                    "import/eval/success_rate": evaluation.get("success_rate"),
                    "import/eval/win_rate": evaluation.get("win_rate"),
                    "import/eval/num_episodes": evaluation.get("num_episodes"),
                    "import/eval/std_reward": metrics.get("std_reward"),
                    "import/eval/std_episode_length": metrics.get("std_episode_length", metrics.get("std_length")),
                    "import/eval/max_reward": metrics.get("max_reward"),
                    "import/eval/min_reward": metrics.get("min_reward"),
                    "import/eval/success_count": metrics.get("success_count"),
                    "import/eval/win_count": metrics.get("win_count"),
                }
                for tag, value in scalar_map.items():
                    _write_scalar(writer, tag, value, step)

            def _episode_values(values: Any) -> list[Any]:
                if not isinstance(values, list):
                    return []
                if max_episode_points is not None:
                    return list(values[:max_episode_points])
                return list(values)

            if include_episode_rewards:
                for index, value in enumerate(_episode_values(evaluation.get("episode_rewards")), start=1):
                    _write_scalar(writer, "import/eval/episode_reward", value, index)
            if include_episode_lengths:
                for index, value in enumerate(_episode_values(evaluation.get("episode_lengths")), start=1):
                    _write_scalar(writer, "import/eval/episode_length", value, index)
            if include_episode_successes:
                for index, value in enumerate(_episode_values(evaluation.get("episode_successes")), start=1):
                    _write_scalar(writer, "import/eval/episode_success", 1.0 if bool(value) else 0.0, index)

    job_summary = {
        "duration_seconds": result.get("duration_seconds"),
        "completed_iterations": result.get("completed_iterations"),
        "total_iterations": result.get("total_iterations"),
    }
    _write_json_text(writer, "import/job/summary", job_summary, 0)

    if include_text_logs:
        service_log_path = resolved_storage.get("service_log_path")
        coordinator_log_path = resolved_storage.get("coordinator_log_path")
        for tag, candidate in [
            ("logs/service", service_log_path),
            ("logs/coordinator", coordinator_log_path),
        ]:
            if not candidate:
                continue
            text = _safe_read_text(Path(str(candidate)).expanduser().resolve(), max_chars=max_text_chars)
            _write_text(writer, tag, text, 0)

    writer.flush()
    writer.close()
    if _event_files_exist(event_dir):
        result["tensorboard_path"] = event_dir.as_posix()
    return result


def runtime_dir(project_dir: Optional[Path]) -> Path:
    if project_dir is None:
        return (Path.cwd() / ".rayexp" / "runtime").resolve()
    path = (project_dir / ".rayexp" / "runtime").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def tensorboard_state_path(project_dir: Optional[Path]) -> Path:
    return runtime_dir(project_dir) / "tensorboard_state.json"


def tensorboard_log_path(project_dir: Optional[Path]) -> Path:
    return runtime_dir(project_dir) / "tensorboard.log"


def _is_pid_running(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _stop_pid(pid: int, *, timeout_s: float = 5.0) -> bool:
    if not _is_pid_running(pid):
        return True
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    deadline = time.time() + max(0.1, timeout_s)
    while time.time() < deadline:
        if not _is_pid_running(pid):
            return True
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        return not _is_pid_running(pid)
    return not _is_pid_running(pid)


def load_tensorboard_state(project_dir: Optional[Path]) -> Dict[str, Any]:
    path = tensorboard_state_path(project_dir)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_tensorboard_state(project_dir: Optional[Path], payload: Dict[str, Any]) -> None:
    path = tensorboard_state_path(project_dir)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def resolve_tensorboard_logdir(logdir: Any, *, project_dir: Optional[Path], cache_subdir: str = "tensorboard_cache") -> Path:
    text = str(logdir or "").strip()
    if not text:
        raise ValueError("tensorboard logdir is required")
    if is_http_url(text):
        cache_root = runtime_dir(project_dir) / cache_subdir
        cache_root.mkdir(parents=True, exist_ok=True)
        archive_path = Path(materialize_http_artifact(text, cache_dir=cache_root))
        if archive_path.suffix.lower() == ".zip" and is_directory_bundle(archive_path):
            extract_dir = cache_root / archive_path.stem
            extract_directory_bundle(archive_path, extract_dir)
            return extract_dir.resolve()
        return archive_path.resolve()
    path = Path(text).expanduser()
    if not path.is_absolute():
        if project_dir is None:
            path = (Path.cwd() / path).resolve()
        else:
            path = (project_dir / path).resolve()
    else:
        path = path.resolve()
    return path


def start_tensorboard(
    *,
    logdir: Path,
    project_dir: Optional[Path],
    host: str,
    port: int,
    source_logdir: Optional[str] = None,
    source_job_id: Optional[str] = None,
) -> Dict[str, Any]:
    existing = load_tensorboard_state(project_dir)
    existing_pid = int(existing.get("pid", 0) or 0)
    desired_logdir = logdir.resolve().as_posix()
    desired_host = str(host)
    desired_port = int(port)
    if existing_pid and _is_pid_running(existing_pid):
        existing_logdir = str(existing.get("logdir") or "").strip()
        existing_host = str(existing.get("host") or "").strip()
        existing_port = int(existing.get("port", 0) or 0)
        if existing_logdir == desired_logdir and existing_host == desired_host and existing_port == desired_port:
            return {
                "started": True,
                "reused_existing": True,
                "pid": existing_pid,
                "logdir": existing.get("logdir"),
                "url": existing.get("url"),
                "log_path": existing.get("log_path"),
            }
        _stop_pid(existing_pid)

    command = [
        sys.executable,
        "-m",
        "tensorboard.main",
        "--logdir",
        desired_logdir,
        "--host",
        desired_host,
        "--port",
        str(desired_port),
    ]
    log_path = tensorboard_log_path(project_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        log_file.close()

    # Fail fast when TensorBoard exits immediately, which commonly happens when
    # the target port is already occupied. Without this check the CLI reports a
    # started process but leaves a dead PID in state.
    deadline = time.time() + 1.0
    while time.time() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            recent_log = _safe_read_text(log_path, max_chars=4000) or ""
            details = recent_log.strip() or "no log output captured"
            raise RuntimeError(
                f"TensorBoard failed to start (exit_code={exit_code}) for logdir={desired_logdir}. "
                f"Recent log:\n{details}"
            )
        time.sleep(0.1)

    payload = {
        "pid": process.pid,
        "logdir": desired_logdir,
        "source_logdir": str(source_logdir or "").strip() or None,
        "source_job_id": str(source_job_id or "").strip() or None,
        "host": desired_host,
        "port": desired_port,
        "url": f"http://{desired_host}:{desired_port}",
        "log_path": log_path.as_posix(),
    }
    save_tensorboard_state(project_dir, payload)
    return {"started": True, "reused_existing": False, **payload}


def stop_tensorboard(*, project_dir: Optional[Path]) -> Dict[str, Any]:
    payload = load_tensorboard_state(project_dir)
    pid = int(payload.get("pid", 0) or 0)
    if pid and _is_pid_running(pid):
        _stop_pid(pid)
        return {"stopped": True, "pid": pid, "log_path": payload.get("log_path")}
    return {"stopped": False, "pid": pid or None, "log_path": payload.get("log_path")}


def tensorboard_status(*, project_dir: Optional[Path]) -> Dict[str, Any]:
    payload = load_tensorboard_state(project_dir)
    pid = int(payload.get("pid", 0) or 0)
    running = bool(pid and _is_pid_running(pid))
    return {
        "configured": bool(payload),
        "running": running,
        "pid": pid or None,
        "logdir": payload.get("logdir"),
        "source_logdir": payload.get("source_logdir"),
        "source_job_id": payload.get("source_job_id"),
        "url": payload.get("url"),
        "log_path": payload.get("log_path"),
    }
