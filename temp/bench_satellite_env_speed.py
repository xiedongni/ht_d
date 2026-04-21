import time
import pathlib
import sys
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.compute_graph2 import ProxyEnv
from src.ob_gym_multi_satellite import MultiAgentOrbitalSatelliteEnv

with open('configs/environment/mul_env_satellite.yaml', 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

cfg_proxy = dict(cfg)
cfg_proxy['debug_schedule'] = False
cfg_proxy['debug_step'] = False
cfg_proxy['max_processes'] = 1

print('--- benchmark start ---')

# ProxyEnv benchmark
proxy = ProxyEnv(**cfg_proxy)
proxy.reset()
a_trainer = np.array([0.1, 0.1, 0.1], dtype=np.float32)
proxy_times = []
for _ in range(3):
    t0 = time.perf_counter()
    proxy.step(a_trainer)
    proxy_times.append(time.perf_counter() - t0)

# Direct env benchmark
env_cfg = dict(cfg)
env_cfg.pop('module', None)
env_cfg.pop('class', None)
env = MultiAgentOrbitalSatelliteEnv(**env_cfg)
env.reset()
actions = {name: np.array([0.1, 0.1, 0.1], dtype=np.float32) for name in env.agent_names}
direct_times = []
for _ in range(3):
    t0 = time.perf_counter()
    env.step(actions)
    direct_times.append(time.perf_counter() - t0)

# Kernel benchmark: single satellite propagation only
state = env._generate_random_state()
sat = env.satellites[env.red_agents[0]]
prop_times = []
for _ in range(5):
    t0 = time.perf_counter()
    env._propagate_with_orbital_mechanics(state, sat, env.dt)
    prop_times.append(time.perf_counter() - t0)

print('proxy_step_s=', proxy_times, 'avg=', sum(proxy_times)/len(proxy_times))
print('direct_step_s=', direct_times, 'avg=', sum(direct_times)/len(direct_times))
print('propagate_once_s=', prop_times, 'avg=', sum(prop_times)/len(prop_times))
print('--- benchmark end ---')
