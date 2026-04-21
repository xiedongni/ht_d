import pathlib
import sys
import time

import numpy as np
import yaml

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))

from src.engine.compute_graph2 import ProxyEnv


def load_env_config() -> dict:
    config_path = folder / "configs" / "environment" / "mul_env_satellite.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ms(x: float) -> float:
    return round(x * 1000.0, 3)


if __name__ == "__main__":
    t_process_0 = time.perf_counter()

    t0 = time.perf_counter()
    config = load_env_config()
    config["debug_schedule"] = False
    config["debug_step"] = False
    config["max_processes"] = 1
    t_load_cfg = time.perf_counter() - t0

    t0 = time.perf_counter()
    proxy_env = ProxyEnv(**config)
    t_create_env = time.perf_counter() - t0

    t0 = time.perf_counter()
    reset_result = proxy_env.reset()
    t_reset = time.perf_counter() - t0

    trainer_action = np.array([0.1, 0.1, 0.1], dtype=np.float32)

    t0 = time.perf_counter()
    result = proxy_env.step(trainer_action)
    t_step0 = time.perf_counter() - t0

    t_total = time.perf_counter() - t_process_0

    print({
        "load_config_ms": ms(t_load_cfg),
        "create_env_ms": ms(t_create_env),
        "reset_ms": ms(t_reset),
        "step0_ms": ms(t_step0),
        "process_start_to_step0_return_ms": ms(t_total),
        "obs_shape": tuple(reset_result[0].shape) if isinstance(reset_result, tuple) else None,
        "terminated": result[2],
        "truncated": result[3],
    })
