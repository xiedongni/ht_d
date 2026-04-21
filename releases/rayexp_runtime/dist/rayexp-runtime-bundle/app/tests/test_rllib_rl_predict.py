from __future__ import annotations

import threading
import time

import numpy as np
from gymnasium import spaces

import src.impl.rllib_rl as rllib_rl_module
from src.impl.rllib_rl import RLlibRL


class _FakeEnv:
    def __init__(self):
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.config = {"training_agent_key": "red_0"}
        self._rayrl_metadata = {
            "rllib_env_name": "fake_env",
            "rllib_env_config": dict(self.config),
            "rllib_multi_agent": False,
            "training_agent_key": "red_0",
            "agent_ids": ["red_0"],
            "observation_spaces": {},
            "action_spaces": {},
            "default_policy_id": "default_policy",
        }


class _FakePolicy:
    def get_initial_state(self):
        return [np.array([0.0, 0.0], dtype=np.float32)]


class _FakeAlgo:
    def __init__(self):
        self.calls = []

    def get_policy(self, policy_id):
        assert policy_id == "default_policy"
        return _FakePolicy()

    def compute_single_action(self, **kwargs):
        self.calls.append(kwargs)
        state = kwargs.get("state")
        assert state is not None
        next_state = [np.array(state[0], copy=True) + 1.0]
        action = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        return action, next_state, {"ok": True}


def test_rllib_predict_tracks_lstm_state_prev_action_and_reward():
    env = _FakeEnv()
    algorithm = RLlibRL(
        env=env,
        algorithm="PPO",
        rllib={
            "model": {
                "use_lstm": True,
                "lstm_use_prev_action": True,
                "lstm_use_prev_reward": True,
            }
        },
    )
    fake_algo = _FakeAlgo()
    algorithm.algo = fake_algo

    algorithm.reset_inference_state()
    first_action = algorithm.predict(observations=np.zeros((4,), dtype=np.float32), deterministic=True)
    algorithm.record_inference_reward(1.25)
    second_action = algorithm.predict(observations=np.ones((4,), dtype=np.float32), deterministic=True)

    assert np.allclose(first_action, np.array([0.1, 0.2, 0.3], dtype=np.float32))
    assert np.allclose(second_action, np.array([0.1, 0.2, 0.3], dtype=np.float32))
    assert len(fake_algo.calls) == 2
    assert np.allclose(fake_algo.calls[0]["state"][0], np.array([0.0, 0.0], dtype=np.float32))
    assert np.allclose(fake_algo.calls[1]["state"][0], np.array([1.0, 1.0], dtype=np.float32))
    assert np.allclose(fake_algo.calls[0]["prev_action"], np.zeros((3,), dtype=np.float32))
    assert np.allclose(fake_algo.calls[1]["prev_action"], np.array([0.1, 0.2, 0.3], dtype=np.float32))
    assert fake_algo.calls[0]["prev_reward"] == 0.0
    assert fake_algo.calls[1]["prev_reward"] == 1.25


def test_rllib_register_env_is_serialized_across_threads(monkeypatch):
    env = _FakeEnv()
    algorithm = RLlibRL(env=env, algorithm="PPO")

    active = {"count": 0, "max": 0}
    lock = threading.Lock()

    def _fake_register_env(name, creator):
        del name, creator
        with lock:
            active["count"] += 1
            active["max"] = max(active["max"], active["count"])
        time.sleep(0.05)
        with lock:
            active["count"] -= 1

    monkeypatch.setattr(
        rllib_rl_module,
        "_ensure_rllib",
        lambda: (_fake_register_env, {"PPO": object}),
    )

    threads = [threading.Thread(target=algorithm._register_env) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert active["max"] == 1
