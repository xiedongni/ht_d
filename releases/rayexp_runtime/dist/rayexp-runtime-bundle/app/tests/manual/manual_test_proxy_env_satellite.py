import pathlib
import sys

import numpy as np
import yaml

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

from src.engine.compute_graph2 import ProxyEnv


def load_env_config() -> dict:
    config_path = folder / "configs" / "environment" / "mul_env_satellite_rho_orbit.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    config = load_env_config()
    config["debug_schedule"] = False
    config["debug_step"] = False
    config["max_processes"] = 1
    print(config)

    print("[Test] creating ProxyEnv", flush=True)
    proxy_env = ProxyEnv(**config)
    print("[Test] ProxyEnv created, calling reset", flush=True)
    reset_result = proxy_env.reset()
    print("reset:", reset_result)

    trainer_action = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    for i in range(3):
        print(f"[Test] before step {i}", flush=True)
        result = proxy_env.step(trainer_action)
        print(f"[Test] after step {i}", flush=True)
        print(i, ":", result)
