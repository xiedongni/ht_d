from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from demo_ext.dependencies import (
    compute_reward_scale,
    load_env_defaults,
    native_add_numbers,
    native_library_summary,
    tool_signature,
)
from src.testing.dummy_env import TinyCounterEnv


class DemoCounterEnv(TinyCounterEnv):
    def __init__(self, **kwargs):
        project_root = Path(kwargs.get("project_root") or Path(__file__).resolve().parents[2])
        settings = load_env_defaults(project_root / "resources" / "data" / "env_defaults.yaml")
        reward_bonus = float(kwargs.get("reward_bonus", settings.get("reward_bonus", 0.0)))
        kwargs.setdefault("max_episode_steps", int(kwargs.get("max_episode_steps", settings.get("max_episode_steps", 4))))
        kwargs.setdefault(
            "reward_scale",
            compute_reward_scale(float(settings.get("reward_scale", 1.0)), reward_bonus),
        )
        super().__init__(**kwargs)
        self._project_root = project_root
        self._reward_bonus = reward_bonus
        self._obs_bias = np.array(
            [
                float(settings.get("obs_bias", 0.0)),
                float(settings.get("action_bias", 0.0)),
            ],
            dtype=np.float32,
        )
        self._tool_output = tool_signature(project_root / "resources" / "bin" / "demo_tool.sh")
        self._native_summary = native_library_summary(project_root)
        self._settings_name = str(settings.get("name", "demo"))

    def _append_native_add_info(self, info: Dict[str, Any], left: int, right: int) -> Dict[str, Any]:
        add_result = native_add_numbers(self._project_root, left, right)
        info["nativeLibraryPath"] = self._native_summary["path"]
        info["nativeLibraryMessage"] = self._native_summary["message"]
        info["nativeAddInputs"] = add_result["inputs"]
        info["nativeAddResult"] = add_result["result"]
        return info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        obs = obs + self._obs_bias
        info = dict(info)
        info["settingsName"] = self._settings_name
        info["toolOutput"] = self._tool_output
        info["projectRoot"] = self._project_root.as_posix()
        info = self._append_native_add_info(info, 1, 3)
        return obs.astype(np.float32), info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = super().step(action)
        obs = obs + self._obs_bias
        reward = float(reward + self._reward_bonus)
        info = dict(info)
        info["toolOutput"] = self._tool_output
        info["rewardBonus"] = self._reward_bonus
        info = self._append_native_add_info(info, self.steps, 8)
        return obs.astype(np.float32), reward, terminated, truncated, info
