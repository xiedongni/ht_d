# 配置模型与样例

## 1. 配置层次

当前主配置模型建议分为三层：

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
  job_store:
    enabled: true
    backend: filesystem
    root_dir: ./artifacts/job_store
    index:
      root_dir: ./artifacts/job_store/index
      shard_count: 256
      authoritative: true
  artifact_storage:
    enabled: true
    backend: filesystem
    root_dir: ./artifacts/persisted
  artifact_policy:
    mode: local_cache_and_remote_persist
  runtime_guards:
    parallelism:
      enabled: true
      mode: warn
      max_estimated_inner_workers: 64
      max_estimated_total_workers: 96
    active_jobs:
      enabled: true
      mode: strict
      max_active_jobs: 8
      max_running_jobs: 4
      stale_after_seconds: 1800
    progress_watchdog:
      enabled: true
      timeout_seconds: 1800
```

其中：

- `system.runtime_guards` 是项目级运行保护配置
- 它不直接改写实验里的训练参数或环境参数
- 它的作用是对最终渲染出来的配置做风险检查，并决定：
  - 只给 warning
  - 还是直接拒绝提交

当前 `parallelism` guard 支持的模式：

- `off`
  不检查
- `warn`
  超过阈值时，在 render / submit 结果里返回 warning
- `strict`
  超过阈值时直接阻止提交

当前还支持：

- `system.runtime_guards.active_jobs`
  提交前检查当前项目已有的活跃任务压力，可按 `warn/strict` 决定只是提示还是直接拒绝提交
- `system.runtime_guards.progress_watchdog`
  在 submit 时注入到运行配置里，供 job manager 在运行期判断“任务是否长时间无进度”

## 3. 环境与仿真拆分示例

当前主运行链路采用下面的规则：

- `configs/environments/*.yaml` 必须定义 `environment`
- `environment.module/class` 是唯一合法的环境入口
- `simulation` 是可选层
- 需要独立仿真参数时，优先使用 `simulation_ref`
- 纯包装环境、纯计数器环境、纯外部环境适配器可以完全不写 `simulation`

需要注意：

- 这里的 `configs/` 指的是 CLI 项目目录下的 `project-root/configs/`
- 仓库根目录历史遗留的 `configs/` 与 `src/entry.py` 不属于当前主运行链路的配置入口
- 当前实验渲染不会从仓库根目录自动读取这些遗留配置
- 仓库根目录 `configs/` 的定位说明见 [`../../configs/README.md`](/workspace/RayRL_2/HT-EXP/configs/README.md)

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

环境 wrapper 也放在 `environment` 层，例如：

```yaml
name: satellite_1v1_sensor_only_sparse_noise_env

environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
  training_agent_key: red_0
  multi_agent_env: true
  use_compute_graph_proxy: true
  wrappers:
    - module: demo_ext.env_wrappers
      name: ProjectObservationNoiseWrapper
      distribution: student_t
      mode: additive
      scale: 0.02
      df: 6.0
      seed: 20260410
simulation_ref: satellite_1v1_sensor_only_sparse_simulation
simulation:
  max_episode_steps: 8
```

当前规则：

- `environment.wrappers` 是可选列表，按声明顺序包裹环境
- wrapper 可以来自项目源码，例如 `examples/stable_v2_demo/src/demo_ext/env_wrappers.py`
- wrapper 配置会跟随 CLI / HTTP 共用的环境构建链路一起生效
- `ObservationNoiseWrapper` 当前支持 `gaussian`、`student_t`、`uniform`、`laplace`
- `mode` 当前支持 `additive` 和 `multiplicative`
- 字典观测可以用 `per_key` 对不同 key 单独覆盖噪声参数，或设置 `enabled: false` 禁用某个 key 的噪声
- 有 `observation_space` 时会在初始化阶段校验；没有时会在首次实际观测时校验并失败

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

## 5. 算法示例

```yaml
name: rllib_ppo

training:
  module: src.impl.rllib_rl
  name: RLlibRL
  algorithm: PPO
  total_timesteps: 200000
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
    training.total_timesteps:
      kind: values
      values: [200000, 400000]
    training.lr:
      kind: values
      values: [0.0001, 0.0003]
```

## 7. 当前自动补充的运行时配置

实验渲染后，系统当前会自动补充：

- 项目工作台 `runtime_extensions.workspaces`
- 训练目录和存储目录的绝对路径
- `job_store` 的绝对路径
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

## 9. Job 持久化配置

如果希望 job 在 manager actor 被刷新或 CLI 进程退出后仍然可查询，需要开启 `job_store`。

推荐项目配置：

```yaml
system:
  job_store:
    enabled: true
    backend: filesystem
    root_dir: ./artifacts/job_store
    index:
      root_dir: ./artifacts/job_store/index
      shard_count: 256
      authoritative: true
```

对象存储版本也支持，例如 MinIO：

```yaml
system:
  job_store:
    enabled: true
    backend: minio
    bucket: ht-exp
    root_dir: rayexp/job-store
    local_cache_dir: ./artifacts/cache/job_store
    s3:
      endpoint_url: http://127.0.0.1:9000
      access_key_id: minioadmin
      secret_access_key: minioadmin
      region_name: us-east-1
      addressing_style: path
      verify_ssl: false
    index:
      root_dir: rayexp/job-store/index
      shard_count: 256
      authoritative: true
```

含义：

- `root_dir`
  持久化 job 数据根目录。`filesystem` backend 下是本地目录；`minio` backend 下是对象前缀
- `bucket`
  对象存储 backend 使用的 bucket
- `local_cache_dir`
  对象存储 backend 下载 snapshot / logs 时使用的本地缓存目录
- `index.root_dir`
  shard index 根目录。对象存储 backend 下同样是对象前缀
- `index.shard_count`
  分片数，默认 `256`
- `index.authoritative`
  当前语义是“查询以索引为准”，正常路径不会扫描全部 job 目录

注意：

- 项目模式下写在 `system.job_store`
- 原始 HTTP JSON 模式下写在顶层 `job_store`
- 当前支持 `filesystem` 和 `minio`
- 远程集群场景下，`filesystem` 路径应当对执行侧稳定可见
- 对象存储 backend 通过相同的 shard index 逻辑工作，只是实体和索引写到 bucket 中

详细设计见：

- [`../architecture/job_state_store.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/job_state_store.md)

## 10. 运行时资源与第三方库

配置模型中建议显式表达运行时资源，而不是完全依赖底层 Ray 细节。

建议至少能描述：

- Python 源码目录
- Python 依赖
- Native Assets
- Data Assets

详见：

- [`../architecture/runtime_assets.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/runtime_assets.md)

## 11. 并行化配置

建议不要只保留一个笼统的“并行数”，而应按层次表达：

- 实验级并行
- 评估回合并行
- 训练环境并行
- 环境内部并行

详见：

- [`../architecture/parallelism.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/parallelism.md)
