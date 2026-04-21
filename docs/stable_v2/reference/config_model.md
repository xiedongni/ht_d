# 配置模型与样例

## 1. 配置层次

建议分为三层：

- 系统配置
- 模块配置
- 实验配置

模块配置内部当前按下面几组组织：

- 仿真配置
- 环境入口
- 任务
- 算法
- 存储
- Hook
- 并行策略

## 2. 当前系统配置示例

```yaml
project:
  name: stable-v2-demo-example

system:
  execution:
    mode: direct
  ray:
    mode: remote
    address:
  artifact_storage:
    enabled: true
    backend: filesystem
    root_dir: ./artifacts/persisted
  artifact_policy:
    mode: local_cache_and_remote_persist
```

## 3. 环境与仿真拆分示例

`stable_v2` 现在采用下面的规则：

- `configs/environments/*.yaml` 必须定义 `environment`
- `environment.module/class` 是唯一合法的环境入口
- `simulation` 是可选层
- 需要独立仿真参数时，优先使用 `simulation_ref`
- 纯包装环境、纯计数器环境、纯外部环境适配器可以完全不写 `simulation`

需要注意：

- 这里的 `configs/` 指的是 CLI 项目目录下的 `project-root/configs/`
- 仓库根目录历史遗留的 `configs/` 与 `src/entry.py` 不属于 `stable_v2` 的运行时配置入口
- `stable_v2` 的实验渲染不会从仓库根目录自动读取这些遗留配置

```yaml
name: orbital_satellite_base_simulation

simulation:
  backend: orbital_satellite
  time:
    dt: 60
    max_episode_steps: 64
```

```yaml
name: orbital_satellite_base

environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
simulation_ref: orbital_satellite_base_simulation
```

纯环境示例：

```yaml
name: demo_counter_env

environment:
  module: demo_ext.demo_env
  class: DemoCounterEnv
  backend: demo_counter
  multi_agent_env: false
  training_agent_key: red_0
  max_episode_steps: 4
```

说明：

- `configs/simulations/*.yaml`
  放动力学、传播器、轨道、卫星组件、初始状态等底层仿真参数
- `configs/environments/*.yaml`
  放环境入口、包装器、训练代理选择，以及对仿真配置的可选引用
- 当前推荐写法只有两种：
  - 纯环境：只写 `environment`
  - 仿真驱动环境：`environment + simulation_ref`
- 如果确实需要在环境文件内局部覆盖仿真参数，也可以附带 `simulation: {...}`，但它的语义只是覆盖仿真参数，不再承担环境入口定义

## 4. 任务示例

```yaml
name: chase_capture

task:
  type: multi_agent_chase
  objective: red_capture_blue
  reward:
    capture_bonus: 20.0
  success:
    capture_distance_m: 500
```
```

## 5. 算法示例

```yaml
name: rllib_ppo

training:
  module: src.impl.rllib_rl
  name: RLlibRL
  algorithm: PPO
  total_timesteps: 200000
```
```

## 6. 实验示例

```yaml
name: train_chase_demo

experiment:
  task: train
  environment: orbital_satellite_base
  task_definition: chase_capture
  algorithm: rllib_ppo
  storage: http_artifact
```

带参数矩阵的实验示例：

```yaml
name: train_chase_grid

experiment:
  task: train
  environment: orbital_satellite_base
  task_definition: chase_capture
  algorithm: rllib_ppo
  storage: http_artifact
  sweep:
    training.total_timesteps: [200000, 400000]
    training.lr:
      values: [0.0001, 0.0003]
```

## 7. 当前自动补充的运行时配置

实验渲染后，系统当前会自动补充：

- 项目工作台 `runtime_extensions.workspaces`
- 训练目录和存储目录的绝对路径
- 运行时 bundle 预览

这样样例项目中的：

- `src/` 自定义包
- `resources/bin/` 脚本
- `resources/data/` 数据文件

都能随实验一起进入执行链路。

## 8. 参数矩阵

参数矩阵通过 `experiment.sweep` 表达。

规则：

- `sweep` 的键是渲染后配置的点路径
- `sweep` 的值必须是显式描述符，即 `path -> { kind: ..., ... }`
- `kind: values` 用于离散候选值
- `kind: range` / `kind: iterator` 用于范围迭代
- 多个维度之间按笛卡尔积展开
- 普通配置中的列表字段不会被自动识别为 sweep
- 这种显式结构的目的是避免“目标字段本身就是列表类型”时出现二义性
- 旧的裸列表写法和双层 `sweep` 包裹写法都不再支持

例如：

```yaml
sweep:
  training.total_timesteps:
    kind: values
    values: [200000, 400000]
  training.lr:
    kind: range
    start: 0.0001
    stop: 0.0003
    step: 0.0001
```

会展开成多组具体实验，再交给统一提交链路调度。

## 9. 运行时资源与第三方库

配置模型中建议显式表达运行时资源，而不是完全依赖底层 Ray 细节。

建议至少能描述：

- Python 源码目录
- Python 依赖
- Native Assets
- Data Assets

详见：

- [`../architecture/runtime_assets.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/architecture/runtime_assets.md)

## 10. 并行化配置

建议不要只保留一个笼统的“并行数”，而应按层次表达：

- 实验级并行
- 评估回合并行
- 训练环境并行
- 环境内部并行

详见：

- [`../architecture/parallelism.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/architecture/parallelism.md)
