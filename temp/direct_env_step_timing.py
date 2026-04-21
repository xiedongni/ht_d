import time
import pathlib
import sys
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ob_gym_multi_satellite import MultiAgentOrbitalSatelliteEnv

with open("configs/environment/mul_env_satellite.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg.pop("module", None)
cfg.pop("class", None)

env = MultiAgentOrbitalSatelliteEnv(**cfg)
env.reset()
actions = {name: np.array([0.1, 0.1, 0.1], dtype=np.float32) for name in env.agent_names}
vals = []
for i in range(4):
    t0 = time.perf_counter()
    env.step(actions)
    dt = time.perf_counter() - t0
    vals.append(dt)
    print(i, round(dt * 1000, 3), "ms")

print("avg later(1..3) ms", round(sum(vals[1:]) / 3 * 1000, 3))
