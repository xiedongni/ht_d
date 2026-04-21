import pathlib
import sys
import numpy as np
import yaml

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))

from src.engine.compute_graph2 import ProxyEnv


def load_cfg():
    p = folder / "configs" / "environment" / "mul_env_satellite.yaml"
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    cfg = load_cfg()
    cfg["debug_schedule"] = True
    cfg["debug_step"] = False
    cfg["max_processes"] = 1

    env = ProxyEnv(**cfg)
    env.reset()
    print("--- step0 begin ---", flush=True)
    env.step(np.array([0.1, 0.1, 0.1], dtype=np.float32))
    print("--- step0 end ---", flush=True)
