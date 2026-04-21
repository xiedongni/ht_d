import pathlib
import sys
import time

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.compute_graph2 import ProxyEnv


def run_once(cfg):
    t0 = time.perf_counter()
    env = ProxyEnv(**cfg)
    env.reset()
    action = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    t1 = time.perf_counter()
    env.step(action)
    t2 = time.perf_counter()
    return (t2 - t1) * 1000.0, (t2 - t0) * 1000.0


def main():
    with open(ROOT / "configs/environment/mul_env_satellite.yaml", "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)

    base["debug_schedule"] = False
    base["debug_step"] = False
    base["max_processes"] = 1

    cfg_default = yaml.safe_load(yaml.dump(base))

    cfg_no_drag = yaml.safe_load(yaml.dump(base))
    cfg_no_drag["orbital_config"]["drag"]["enabled"] = False

    cfg_realistic_drag = yaml.safe_load(yaml.dump(base))
    cfg_realistic_drag["orbital_config"]["drag"]["enabled"] = True
    cfg_realistic_drag["orbital_config"]["drag"]["rho0"] = 3.0e-12

    for name, cfg in [
        ("default", cfg_default),
        ("no_drag", cfg_no_drag),
        ("realistic_drag", cfg_realistic_drag),
    ]:
        step0_ms, total_ms = run_once(cfg)
        print(name, "step0_ms=", round(step0_ms, 3), "total_ms=", round(total_ms, 3))


if __name__ == "__main__":
    main()
