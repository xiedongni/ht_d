# RLlib 重构使用说明

## 1. 本次重构做了什么

当前项目的训练主路径已经从“`stable-baselines3 + 自定义 RayVecEnv`”切换为“`Ray RLlib + 现有环境适配层`”。

重构后的核心分工如下：

- `src/engine/training_coordinator.py`
  - 负责 Ray 初始化、环境构建、算法构建、训练、评估和保存模型。
- `src/engine/rllib_env.py`
  - 负责把现有环境适配成 RLlib 可接受的单智能体或多智能体环境接口。
- `src/impl/rllib_rl.py`
  - 负责把 Hydra 配置映射到 RLlib 的 `PPOConfig / DQNConfig / SACConfig`。
- `src/training_coordinator.py`
  - 保留兼容入口，旧 import 不需要立刻改。

这意味着：

- 现有环境逻辑和卫星仿真逻辑可以继续复用。
- 训练并行、采样和 checkpoint 交给 RLlib 管理。
- 单智能体和多智能体训练都统一走 RLlib。

## 2. 当前依赖环境

本次实际更新的是 conda 环境 `marl_ray_310`。

已确认的关键版本：

- `ray==2.53.0`
- `tree==0.1.9`，包名为 `dm-tree`
- `pyarrow==23.0.1`
- `lz4==4.4.5`
- `gymnasium==1.2.3`

另外，仓库内依赖声明也已经更新：

- `setup.py` 改为 `ray[rllib]`
- `setup.py` 增加了 `dm-tree`
- `environment.yml` 增加了 `dm-tree`、`pyarrow`、`lz4`

如果你之后需要在新机器复现，建议优先使用 `marl_ray_310`，或者至少保证以上几个依赖存在。

## 3. 训练配置怎么理解

### 单智能体训练

使用 `configs/training/default.yaml`。

关键字段：

- `module: src.impl.rllib_rl`
- `name: RLlibRL`
- `algorithm: PPO`
- `rllib.multi_agent.enabled: false`

### 多智能体训练

使用 `configs/training/multi_agent.yaml`。

关键字段：

- `module: src.impl.rllib_rl`
- `name: RLlibRL`
- `algorithm: PPO`
- `rllib.multi_agent.enabled: true`
- `rllib.multi_agent.shared_policy: true`

这里默认是共享策略：所有 agent 共享同一个 policy。

如果后续你要做“训练红方、蓝方固定策略”或者“不同 agent 使用不同策略”，需要调整：

- `training.rllib.multi_agent.shared_policy`
- `training.rllib.multi_agent.policies_to_train`
- 环境中的 `training_agent_key`
- 非训练 agent 的 `agents` 配置

## 4. 环境是怎么接到 RLlib 的

### 单智能体路径

`SingleAgentRLlibAdapter` 会做两件事：

- 如果底层环境本身是单智能体，直接透传。
- 如果底层环境本身是多智能体，则只暴露 `training_agent_key` 对应的 agent 给训练器。

其他 agent 的动作来源：

- 如果 `environment.agents` 里配置了脚本策略或策略对象，就调用它们。
- 如果没配置，就给它们零动作。

### 多智能体路径

`RLlibMultiAgentAdapter` 会把现有环境的：

- `obs dict`
- `reward dict`
- `terminated dict`
- `truncated dict`
- `info dict`

直接转换成 RLlib 标准 `MultiAgentEnv` 格式，并补上 `__all__`。

## 5. 最常用的运行方式

### 本地最小 PPO 训练

下面这条命令已经在当前仓库里实际跑通过：

```bash
/opt/conda/envs/marl_ray_310/bin/python src/entry.py \
  environment=mul_env_satellite \
  training=multi_agent \
  ray.address=null \
  task=train \
  +evaluate_after_training=false \
  training.total_timesteps=64 \
  training.n_envs=1 \
  training.n_steps=16 \
  training.batch_size=16 \
  training.n_epochs=1 \
  training.checkpoint_dir=./checkpoints/rllib_smoke \
  training.tensorboard_log=null \
  training.rllib.num_env_runners=1 \
  training.rllib.num_envs_per_env_runner=1 \
  training.rllib.train_batch_size=16 \
  training.rllib.minibatch_size=16 \
  training.rllib.rollout_fragment_length=16 \
  environment.max_episode_steps=4 \
  +environment.initial_state_mode=fixed \
  environment.orbital_config.drag.enabled=false \
  environment.orbital_config.radiation.enabled=false
```

这条命令的目的不是训练出有效策略，而是验证：

- Hydra 配置可用
- 多星环境可构建
- RLlib PPO 可运行
- checkpoint 可保存

### 日常训练建议命令

如果你要做正常实验，建议从下面这个版本开始：

```bash
/opt/conda/envs/marl_ray_310/bin/python src/entry.py \
  environment=mul_env_satellite \
  training=multi_agent \
  ray.address=null \
  task=train
```

然后逐步覆盖这些参数：

- `training.total_timesteps`
- `training.rllib.num_env_runners`
- `training.rllib.train_batch_size`
- `training.rllib.minibatch_size`
- `environment.max_episode_steps`
- `environment.orbital_config.drag.enabled`
- `environment.orbital_config.radiation.enabled`

## 6. checkpoint 怎么用

RLlib 的 checkpoint 不是一个单独的 `.zip` 文件，而是一个“目录”。

当前最小训练落盘结果是：

```text
checkpoints/rllib_smoke/model.zip/
  algorithm_state.pkl
  class_and_ctor_args.pkl
  env_runner/
  learner_group/
  rllib_checkpoint.json
```

注意：

- 路径名虽然叫 `model.zip`，但它实际上是一个目录。
- 加载时传这个目录路径即可。

例如服务层或协调器内部使用：

- `./checkpoints/rllib_smoke/model.zip`

## 7. 你应该怎么继续用这个框架

建议按下面顺序：

1. 先用最小命令验证本地配置和环境依赖没问题。
2. 再把 `training.total_timesteps` 提高到真实实验规模。
3. 再逐步打开真实扰动项，例如：
   - `environment.orbital_config.drag.enabled=true`
   - `environment.orbital_config.radiation.enabled=true`
4. 最后再扩大并行度：
   - `training.rllib.num_env_runners`
   - `training.rllib.num_envs_per_env_runner`

## 8. 当前已知注意点

- Ray 2.53 会打印一些新 API 栈和 logger 的 deprecation warning。
  - 这些不影响当前训练链路。
- RLlib checkpoint 使用目录结构，不是单文件。
- 本地 Docker 环境 `/dev/shm` 很小，Ray 会退回 `/tmp`，会影响性能，但不影响功能验证。
- 现在 `PPO / DQN / SAC` 已经接通；如果你要继续接 `A2C / TD3`，需要在 `src/impl/rllib_rl.py` 里继续补对应配置映射。

## 9. 推荐你下一步做的事

如果你的目标是继续把“多星对抗训练”做成正式实验，我建议下一步直接做三件事：

1. 细化 `multi_agent` policy mapping。
   - 明确哪些 agent 共享策略，哪些 agent 固定脚本策略。
2. 整理训练指标。
   - 把红方奖励、蓝方距离、捕获率等指标接到 RLlib result 或自定义 callback。
3. 做一个正式实验配置。
   - 单独新增一个 `configs/training/ppo_satellite_exp.yaml`，不要直接长期覆盖 smoke 参数。
