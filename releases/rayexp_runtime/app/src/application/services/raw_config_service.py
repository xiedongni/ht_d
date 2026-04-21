from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from src.entry_service import (
    build_experiment_config_record,
    prepare_runtime_config,
    run_config,
)


class RawConfigExecutionService:
    def prepare_runtime_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        return prepare_runtime_config(config)

    def build_experiment_config_record(
        self,
        submitted_config: Dict[str, Any],
        *,
        prepared_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return build_experiment_config_record(submitted_config, prepared_config=prepared_config)

    def run_config(
        self,
        config: Dict[str, Any],
        evaluate_episode_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        return run_config(config, evaluate_episode_callback=evaluate_episode_callback)


__all__ = [
    "RawConfigExecutionService",
    "build_experiment_config_record",
    "prepare_runtime_config",
    "run_config",
]
