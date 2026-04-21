import json
import pathlib
import sys
import time
from statistics import mean

import numpy as np
import yaml

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

from src.engine.compute_graph2 import ProxyEnv
from src.util.mult_env_proxy import MulTrainingEnv


def load_env_config() -> dict:
    config_path = folder / "configs" / "environment" / "mul_env_satellite.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class TimedProxyEnv(ProxyEnv):
    def step_timed(self, action, delta=1.0):
        t_total_0 = time.perf_counter()
        timings = {
            "init_pool_s": 0.0,
            "construct_actions_s": 0.0,
            "schedule_s": 0.0,
            "process_results_s": 0.0,
        }

        if self.done and not self.auto_reset:
            timings["total_s"] = time.perf_counter() - t_total_0
            return self.step_result, timings

        if self.has_compute_graph:
            t0 = time.perf_counter()
            self._init_pool()
            timings["init_pool_s"] = time.perf_counter() - t0

        self.time += delta

        if isinstance(self.env, MulTrainingEnv):
            t0 = time.perf_counter()
            action = self.env.construct_actions(action)
            timings["construct_actions_s"] = time.perf_counter() - t0

        input_kwargs = {"action": action, "env_state": self.env_state}
        self.executate_map = input_kwargs
        self.result_map = {}

        if self.has_compute_graph:
            t0 = time.perf_counter()
            self.schedule()
            timings["schedule_s"] = time.perf_counter() - t0
            output_results = self.result_map
            observation, reward, terminated, truncated, info = (
                output_results.get("observation"),
                output_results.get("reward"),
                output_results.get("terminated", False),
                output_results.get("truncated", False),
                output_results.get("info"),
            )
            self.env_state = output_results.get("env_state")
        else:
            observation, reward, terminated, truncated, info = self.env.step(action)

        if isinstance(self.env, MulTrainingEnv):
            t0 = time.perf_counter()
            observation, reward, terminated, truncated, info = self.env.process_results(
                (observation, reward, terminated, truncated, info)
            ).values()
            timings["process_results_s"] = time.perf_counter() - t0

        self.step_result = (observation, reward, terminated or truncated, info)
        self.done = terminated or truncated
        if self.done:
            self.env_state = None
            if self.auto_reset:
                self.reset()

        timings["total_s"] = time.perf_counter() - t_total_0
        return (observation, reward, terminated, truncated, info), timings


def fmt_ms(x):
    return round(x * 1000.0, 3)


if __name__ == "__main__":
    config = load_env_config()
    config["debug_schedule"] = False
    config["debug_step"] = False
    config["max_processes"] = 1

    t0 = time.perf_counter()
    env = TimedProxyEnv(**config)
    create_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    reset_result = env.reset()
    reset_s = time.perf_counter() - t0

    print("create_env_s:", fmt_ms(create_s), "ms")
    print("reset_s:", fmt_ms(reset_s), "ms")
    print("reset_obs_shape:", reset_result[0].shape if isinstance(reset_result, tuple) else None)

    trainer_action = np.array([0.1, 0.1, 0.1], dtype=np.float32)

    per_step = []
    num_steps = 4
    for i in range(num_steps):
        result, timing = env.step_timed(trainer_action)
        per_step.append(timing)
        print(f"step {i} timing(ms):", {k: fmt_ms(v) for k, v in timing.items()})
        terminated, truncated = result[2], result[3]
        print(f"step {i} flags: terminated={terminated}, truncated={truncated}")

    # Summary: first step vs later steps
    first = per_step[0]
    later = per_step[1:] if len(per_step) > 1 else per_step

    summary = {
        "first_step_ms": {k: fmt_ms(v) for k, v in first.items()},
        "later_avg_ms": {k: fmt_ms(mean([d[k] for d in later])) for k in first.keys()},
    }

    print("summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
