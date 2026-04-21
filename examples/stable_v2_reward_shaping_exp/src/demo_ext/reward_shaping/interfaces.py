from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass
class RewardShapingResult:
    raw_reward: float
    shaped_reward: float
    shaping_reward: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


class StateAdapter(ABC):
    @abstractmethod
    def transform_observation(self, observation: Any, info: Mapping[str, Any] | None = None) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def transform_action(self, action: Any) -> np.ndarray:
        raise NotImplementedError


class RewardShapingRuntime(ABC):
    @abstractmethod
    def reset(self, observation: Any, info: Mapping[str, Any] | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def step(
        self,
        *,
        action: Any,
        next_observation: Any,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any] | None = None,
    ) -> RewardShapingResult:
        raise NotImplementedError

    def close(self) -> None:
        return None


class RewardShapingTrainer(ABC):
    @abstractmethod
    def fit(self, dataset_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
        raise NotImplementedError


class TrajectoryCollector(ABC):
    @abstractmethod
    def on_reset(self, observation: Any, info: Mapping[str, Any] | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_step(
        self,
        *,
        action: Any,
        next_observation: Any,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None
