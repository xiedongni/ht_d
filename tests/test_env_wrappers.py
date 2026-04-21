from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pytest

from src.envs.wrappers import ObservationNoiseWrapper


class _DictObservationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Dict(
            {
                "vec": gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32),
                "score": gym.spaces.Box(low=0, high=100, shape=(), dtype=np.int32),
            }
        )
        self.action_space = gym.spaces.Discrete(2)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        del seed, options
        return {
            "vec": np.array([0.2, -0.1, 0.0], dtype=np.float32),
            "score": np.int32(10),
        }, {}

    def step(self, action):
        del action
        return self.reset()[0], 0.0, False, False, {}


class _NoSpaceScalarEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        del seed, options
        return 5.0, {}

    def step(self, action):
        del action
        return 5.0, 0.0, False, False, {}


class _UnsupportedObservationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Text(max_length=8)
        self.action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        del seed, options
        return "bad", {}

    def step(self, action):
        del action
        return "bad", 0.0, False, False, {}


def test_observation_noise_wrapper_supports_box_like_float_observations():
    env = gym.make("CartPole-v1")
    wrapped = ObservationNoiseWrapper(
        env,
        distribution="gaussian",
        mode="additive",
        scale=0.01,
        seed=123,
    )

    obs, _info = wrapped.reset(seed=123)

    assert isinstance(obs, np.ndarray)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == env.observation_space.dtype


def test_observation_noise_wrapper_supports_dict_and_integer_values():
    env = _DictObservationEnv()
    wrapped = ObservationNoiseWrapper(
        env,
        distribution="student_t",
        mode="multiplicative",
        scale=0.05,
        df=6.0,
        seed=7,
    )

    obs, _info = wrapped.reset()

    assert isinstance(obs, dict)
    assert obs["vec"].shape == (3,)
    assert obs["vec"].dtype == np.float32
    assert isinstance(obs["score"].item() if hasattr(obs["score"], "item") else obs["score"], (int, np.integer))
    assert int(obs["score"]) >= 0


def test_observation_noise_wrapper_supports_per_key_overrides_for_dict_observations():
    env = _DictObservationEnv()
    wrapped = ObservationNoiseWrapper(
        env,
        distribution="uniform",
        mode="additive",
        low=0.25,
        high=0.25,
        per_key={
            "score": {"enabled": False},
            "vec": {"low": 0.5, "high": 0.5},
        },
    )

    obs, _info = wrapped.reset()

    np.testing.assert_allclose(obs["vec"], np.array([0.7, 0.4, 0.5], dtype=np.float32))
    assert int(obs["score"]) == 10


def test_observation_noise_wrapper_validates_runtime_when_observation_space_is_missing():
    env = _NoSpaceScalarEnv()
    wrapped = ObservationNoiseWrapper(
        env,
        distribution="laplace",
        mode="additive",
        scale=0.1,
        seed=11,
    )

    obs, _info = wrapped.reset()

    assert isinstance(obs, float)
    assert obs != 5.0


def test_observation_noise_wrapper_rejects_unsupported_observation_spaces():
    with pytest.raises(TypeError, match="unsupported observation space"):
        ObservationNoiseWrapper(_UnsupportedObservationEnv())
