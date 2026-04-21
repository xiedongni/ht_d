import yaml
import pathlib
import sys
import os
import numpy as np

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

from src.engine.auto_config import AnyModule
from src.engine.compute_graph2 import ProxyEnv


config_str = """
module: "src.ob_gym_multi"
class: "MultiAgentOrbitalEnv"
training_agent_key: red_0
multi_agent_env: true

# 基础参数
dt: 120.0
max_episode_steps: 50
dvA_step_max: 3.0
dvB_step_max: 1.0
R_cap: 3000.0
n: 0.0000727

# 多智能体设置
num_red: 2
num_blue: 2
# red_names: ["red_0", "red_1"]
# blue_names: ["blue_0", "blue_1"]

agents:
  red_1:
    config_path: configs/agents/red_agent.yaml
  blue_0:
    config_path: configs/agents/blue_agent.yaml
  blue_1:
    module: src.impl.basic_policy
    name: BasicPolicy
    policy: random_B_impulse

# 奖励设置
reward_scale: 0.0001
red_reward_threshold: 3000.0
red_team_weight: 0.5
red_personal_weight: 0.5

# 轨道传播配置
orbital_config:
  module: "src.modules.sim.orbitalMechanics"
  name: "OrbitalMechanics"
  orbit_type: "rv"
  propagate_type: "multi"
  time: "2026-01-01 12:00:00"
  time_unit: "s"
  delta: 120.0
  steps: 6
  J2:
    enabled: false
  J3:
    enabled: false
  drag: {'enabled': False, 'C_D': 2.2, 'A_over_m': 0.01, 'rho0': 1.225}
  radiation: {'enabled': False, 'C_R': 1.5, 'A_over_m': 0.01, 'Wdivc_s': 4.56e-6, 'star_position_function': 'sun_position'}
  third_body: []

"""

config_rl = """
module: src.impl.stable_baseline_rl

name: SBRL
algorithm: "PPO"
# 策略网络配置
policy: "MlpPolicy"

# 训练参数
total_timesteps: 30_000
n_envs: 4  # 应与环境配置中的num_envs匹配

# 学习率配置
learning_rate: 0.0003
lr_schedule: "constant"  # constant, linear, cosine

# 折扣因子
gamma: 0.99
gae_lambda: 0.95

# 熵系数
ent_coef: 0.01
ent_coef_schedule: "constant"

# 价值函数系数
vf_coef: 0.5

# 梯度裁剪
max_grad_norm: 0.5

# PPO特定参数
n_steps: 2048
batch_size: 64
n_epochs: 10
clip_range: 0.2
clip_range_schedule: "constant"

# 优化器配置
optimizer: "adam"
adam_epsilon: 1e-5

# 训练日志
verbose: 1
tensorboard_log: "./tensorboard"
log_interval: 10

# 检查点配置
save_freq: 10000
checkpoint_dir: "./checkpoints"
save_replay_buffer: false
save_vecnormalize: false

# 评估配置
eval_freq: 5000
n_eval_episodes: 10
eval_log_path: "./evaluation"
deterministic_eval: true

# 训练后是否评估
evaluate_after_training: true

# 早停配置
early_stopping:
  enabled: false
  patience: 10
  min_delta: 0.01
  metric: "mean_reward"

# 课程学习配置
curriculum:
  enabled: false
  difficulty_schedule: "linear"
  start_difficulty: 0.1
  end_difficulty: 1.0
  update_freq: 10000

# 资源限制
resource_limits:
  max_training_hours: 24
  max_memory_gb: 16
  checkpoint_on_limit: true
"""




if __name__ == "__main__":
    config = yaml.safe_load(config_str)

    print(config)


    proxy_env = ProxyEnv(**config)

    # for i in range(3):
    #     print(i, ":", proxy_env.step({'red_0': np.array([0.1,0.1,0.1]), 'red_1': np.array([0.1,0.1,0.1])}))

    config_rl = yaml.safe_load(config_rl)
    config_rl['env'] = proxy_env

    rl_agent = AnyModule(config_rl)()

    # for episode in range(2):
    #     obs = proxy_env.reset()
    #     done = False
    #     step = 0
    #     while not done:
    #         actions = rl_agent.predict(observations=obs)
    #         obs, reward, done, truncated, info = proxy_env.step(actions)
    #         step += 1
    #         done = rl_agent.done(done=done)
    #     print(f"Episode {episode} finished in {step} steps.")
    rl_agent.train({"total_timesteps": 30000})  # 训练1000步