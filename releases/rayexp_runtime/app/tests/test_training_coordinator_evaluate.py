from __future__ import annotations

import copy
import threading

import src.engine.training_coordinator as training_coordinator_module
from src.engine.training_coordinator import TrainingCoordinator


class DummyEnv:
    def __init__(self):
        self._episode = 0
        self._step = 0
        self.reset_seeds = []

    def reset(self, seed=None):
        self._episode += 1
        self._step = 0
        self.reset_seeds.append(seed)
        return [0.0], {}

    def step(self, action):
        del action
        self._step += 1
        done = self._step >= 2
        captured = self._episode == 1 and done
        info = {"captured_blues": {"blue_0": captured}}
        return [0.0], 1.0, done, False, info


class DummyAlgorithm:
    def predict(self, observations, deterministic=True):
        del observations, deterministic
        return 0


class RecurrentDummyAlgorithm:
    def __init__(self):
        self.reset_calls = 0
        self.rewards = []

    def reset_inference_state(self):
        self.reset_calls += 1

    def record_inference_reward(self, reward):
        self.rewards.append(float(reward))

    def predict(self, observations, deterministic=True):
        del observations, deterministic
        return 0


def test_evaluate_reports_success_and_win_rate(monkeypatch):
    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)

    coordinator = TrainingCoordinator({"training": {"n_eval_episodes": 2}})
    coordinator.env = DummyEnv()
    coordinator.algorithm = DummyAlgorithm()

    result = coordinator.evaluate()

    assert result["episode_rewards"] == [2.0, 2.0]
    assert result["episode_lengths"] == [2, 2]
    assert result["episode_successes"] == [True, False]
    assert result["success_rate"] == 0.5
    assert result["win_rate"] == 0.5

    coordinator.close()


def test_evaluate_uses_incrementing_evaluation_seed(monkeypatch):
    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)

    coordinator = TrainingCoordinator({"training": {"n_eval_episodes": 3, "evaluation_seed": 11}})
    coordinator.env = DummyEnv()
    coordinator.algorithm = DummyAlgorithm()

    result = coordinator.evaluate()

    assert result["episode_lengths"] == [2, 2, 2]
    assert coordinator.env.reset_seeds == [11, 12, 13]

    coordinator.close()


def test_evaluate_resets_recurrent_state_per_episode(monkeypatch):
    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)

    coordinator = TrainingCoordinator({"training": {"n_eval_episodes": 2}})
    coordinator.env = DummyEnv()
    coordinator.algorithm = RecurrentDummyAlgorithm()

    result = coordinator.evaluate()

    assert result["episode_lengths"] == [2, 2]
    assert coordinator.algorithm.reset_calls == 2
    assert coordinator.algorithm.rewards == [1.0, 1.0, 1.0, 1.0]

    coordinator.close()


def test_evaluate_uses_parallel_path_when_configured(monkeypatch):
    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)

    coordinator = TrainingCoordinator(
        {
            "training": {"n_eval_episodes": 4},
            "parallelism": {"evaluation_parallelism": {"num_workers": 2, "mode": "threads"}},
        }
    )
    coordinator.env = DummyEnv()
    coordinator.algorithm = DummyAlgorithm()

    called = {}

    monkeypatch.setattr(TrainingCoordinator, "_can_parallel_evaluate", lambda self, episode_callback=None: True)

    def _fake_parallel(self, *, n_episodes, deterministic, evaluation_seed, episode_callback=None):
        called["args"] = {
            "n_episodes": n_episodes,
            "deterministic": deterministic,
            "evaluation_seed": evaluation_seed,
            "episode_callback": episode_callback,
        }
        return {
            "mean_reward": 3.0,
            "std_reward": 0.0,
            "mean_length": 5.0,
            "std_length": 0.0,
            "episode_rewards": [3.0, 3.0, 3.0, 3.0],
            "episode_lengths": [5, 5, 5, 5],
            "success_rate": 0.25,
            "win_rate": 0.25,
            "episode_successes": [True, False, False, False],
            "num_episodes": 4,
        }

    monkeypatch.setattr(TrainingCoordinator, "_run_parallel_evaluation", _fake_parallel)

    result = coordinator.evaluate()

    assert called["args"]["n_episodes"] == 4
    assert called["args"]["episode_callback"] is None
    assert result["episode_rewards"] == [3.0, 3.0, 3.0, 3.0]
    assert result["success_rate"] == 0.25

    coordinator.close()


def test_evaluate_parallel_config_dispatches_callback_events_during_parallel_run(monkeypatch):
    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)

    coordinator = TrainingCoordinator(
        {
            "training": {"n_eval_episodes": 2},
            "parallelism": {"evaluation_parallelism": {"num_workers": 2, "mode": "threads"}},
        }
    )
    coordinator.env = type("ParallelEnv", (), {"_rayrl_metadata": {"rllib_env_config": {"env_name": "dummy"}}})()
    coordinator.algorithm = DummyAlgorithm()
    monkeypatch.setattr(coordinator, "save_model", lambda path: None)
    monkeypatch.setattr(TrainingCoordinator, "_can_parallel_evaluate", lambda self, episode_callback=None: True)
    callback_seen = threading.Event()

    def _fake_parallel_chunk(
        config,
        env_config,
        checkpoint_path,
        *,
        episode_offset,
        episode_count,
        deterministic,
        evaluation_seed,
        callback_queue=None,
    ):
        del config, env_config, checkpoint_path, deterministic, evaluation_seed
        assert callback_queue is not None
        callback_queue.put({"episode": int(episode_offset) + 1, "step": 1, "reward": 1.0, "done": False, "info": {}, "action": 0})
        assert callback_seen.wait(timeout=1.0)
        result = {
            "episode_offset": int(episode_offset),
            "episode_rewards": [2.0] * int(episode_count),
            "episode_lengths": [2] * int(episode_count),
            "episode_successes": [episode_offset == 0] + [False] * max(0, int(episode_count) - 1),
        }
        return result

    monkeypatch.setattr(training_coordinator_module, "_run_parallel_evaluation_chunk", _fake_parallel_chunk)

    callback_events = []
    def _callback(payload):
        callback_events.append(copy.deepcopy(payload))
        callback_seen.set()

    result = coordinator.evaluate(episode_callback=_callback)

    assert result["episode_lengths"] == [2, 2]
    assert len(callback_events) == 2
    assert [(event["episode"], event["step"]) for event in callback_events] == [(1, 1), (2, 1)]

    coordinator.close()


def test_close_stops_algorithm_and_env(monkeypatch):
    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)

    class DummyAlgoImpl:
        def __init__(self):
            self.stop_calls = 0

        def stop(self):
            self.stop_calls += 1

    class DummyAlgoWrapper:
        def __init__(self):
            self.algo = DummyAlgoImpl()
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    class ClosableEnv:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    coordinator = TrainingCoordinator({"training": {}})
    coordinator.algorithm = DummyAlgoWrapper()
    coordinator.env = ClosableEnv()

    coordinator.close()

    assert coordinator.algorithm is None
    assert coordinator.env.close_calls == 1
