from __future__ import annotations

from typing import Any, Mapping

from src.config_runtime import instantiate_component

from demo_ext.reward_shaping.collector import DirectoryTrajectoryCollector
from demo_ext.reward_shaping.interfaces import RewardShapingRuntime, RewardShapingTrainer, StateAdapter, TrajectoryCollector
from demo_ext.reward_shaping.state_adapters import FlattenStateAdapter, SatelliteSensorObservationAdapter


def _is_component_config(config: Mapping[str, Any] | None) -> bool:
    if not isinstance(config, Mapping):
        return False
    return bool(config.get("module")) and bool(config.get("name") or config.get("class"))


def build_state_adapter(config: Mapping[str, Any] | None = None) -> StateAdapter:
    if _is_component_config(config):
        return instantiate_component(dict(config))
    kind = str((config or {}).get("kind", "flatten")).strip().lower()
    if kind in {"", "default", "flatten"}:
        return FlattenStateAdapter()
    if kind in {"satellite_sensor_only", "satellite_sensor", "satellite"}:
        return SatelliteSensorObservationAdapter(
            include_self_state=bool((config or {}).get("include_self_state", True)),
            include_time=bool((config or {}).get("include_time", True)),
            include_sun_angle=bool((config or {}).get("include_sun_angle", True)),
            include_self_dv=bool((config or {}).get("include_self_dv", True)),
            include_sensor_features=bool((config or {}).get("include_sensor_features", True)),
            clip_abs=(config or {}).get("clip_abs"),
        )
    raise ValueError(f"unsupported state adapter kind={kind}")


def build_trajectory_collector(config: Mapping[str, Any], *, state_adapter: StateAdapter) -> TrajectoryCollector:
    if _is_component_config(config):
        return instantiate_component(dict(config), state_adapter=state_adapter)
    kind = str(config.get("kind", "directory_npz")).strip().lower()
    if kind in {"directory_npz", "directory", "npz"}:
        output_dir = str(config.get("output_dir") or "").strip()
        if not output_dir:
            raise ValueError("trajectory collector requires output_dir")
        return DirectoryTrajectoryCollector(
            output_dir=output_dir,
            state_adapter=state_adapter,
            overwrite=bool(config.get("overwrite", False)),
            dataset_name=str(config.get("dataset_name") or "").strip() or None,
        )
    raise ValueError(f"unsupported trajectory collector kind={kind}")


def build_reward_shaping_runtime(config: Mapping[str, Any], *, state_adapter: StateAdapter) -> RewardShapingRuntime:
    if _is_component_config(config):
        return instantiate_component(dict(config), state_adapter=state_adapter)
    algorithm = str(config.get("algorithm") or "").strip().lower()
    if algorithm == "top":
        from demo_ext.reward_shaping.algorithms.top import TopRewardShapingRuntime

        runtime_config = dict(config)
        runtime_config.pop("state_adapter", None)
        return TopRewardShapingRuntime(state_adapter=state_adapter, **runtime_config)
    raise ValueError(f"unsupported reward shaping algorithm={algorithm}")


def build_reward_shaping_trainer(config: Mapping[str, Any], *, state_adapter: StateAdapter | None = None) -> RewardShapingTrainer:
    if _is_component_config(config):
        kwargs = {}
        if state_adapter is not None:
            kwargs["state_adapter"] = state_adapter
        return instantiate_component(dict(config), **kwargs)
    algorithm = str(config.get("algorithm") or "").strip().lower()
    if algorithm == "top":
        from demo_ext.reward_shaping.algorithms.top import TopRewardShapingTrainer

        return TopRewardShapingTrainer(**dict(config))
    raise ValueError(f"unsupported reward shaping trainer algorithm={algorithm}")
