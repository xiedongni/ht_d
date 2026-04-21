import yaml
import pathlib
import sys
import os
import numpy as np

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

from src.engine.compute_graph2 import ProxyEnv


config_str = """
module: "src.ob_gym_multi"  # 修改为你的实际路径
class: "MultiAgentOrbitalEnv"
dt: 120.0
max_episode_steps: 50
dvA_step_max: 3.0
dvB_step_max: 1.0
R_cap: 3000.0
n: 0.0000727
B_policy: {
    "module": "src.ob_gym",
    "name": "greedy_B_impulse"
}
"orbital_config": {
    "module": "src.modules.sim.orbitalMechanics",
    "name": "OrbitalMechanics",
    "orbit_type": "rv",
    'propagate_type': 'multi',
    'delta': 600,  # 10分钟
    'time_unit': 's',
    'steps': 6,  # 1小时内的6个点
    'J2': {'enabled': True},
    'J3': {'enabled': False},
    'drag': {'enabled': False, 'C_D': 2.2, 'A_over_m': 0.01, 'rho0': 1.225},
    'radiation': {'enabled': False, 'C_R': 1.5, 'A_over_m': 0.01, 'Wdivc_s': 4.56e-6, 'star_position_function': 'sun_position'},
    'third_body': []
}
"""



if __name__ == "__main__":
    config = yaml.safe_load(config_str)

    print(config)


    proxy_env = ProxyEnv(**config)

    for i in range(3):
        print(i, ":", proxy_env.step({'red_0': np.array([0.1,0.1,0.1]), 'red_1': np.array([0.1,0.1,0.1])}))