# 配置解析与生效参考

本文档说明当前项目化 `rayexp` 配置是如何被解析、合并和真正生效的，重点覆盖：

- 项目配置入口和配置根目录
- 模块 ref / `export_name` 解析
- 实验渲染时的合并顺序
- `submitted_config` / `effective_config` 的区别
- `storage`、`artifact_storage`、`job_store`、`client_runtime_env.storage` 的职责边界
- `sweep` 的展开和提交行为
- `parallelism` 的当前状态与限制

如果你想先看“怎么用”，而不是先看“怎么解析”，推荐先看：

- [`projects-and-configuration.md`](projects-and-configuration.md)
- [`running-experiments.md`](running-experiments.md)
- [`storage-and-artifacts.md`](storage-and-artifacts.md)

## 1. 配置入口

当前项目化主链路主要读取三类内容：

- 项目系统配置：`<project>/.rayexp/project.yaml`
- 模块配置：`<project>/resources/default_config/<group>/*.yaml`
- 旧项目兼容模块配置：`<project>/configs/<group>/*.yaml`
- 实验配置：`<project>/experiments/*.yaml`

需要注意：

- 当前项目优先使用 `resources/default_config/`
- 如果不存在 `resources/default_config/`，才回退到旧的 `configs/`
- 也就是说，项目不会同时把两个配置根目录合并在一起使用

对应实现：

- [`../../src/application/services/project_service.py`](../../src/application/services/project_service.py)

## 2. 模块组与 ref 解析

当前模块组包括：

- `systems`
- `simulations`
- `environments`
- `blue_policies`
- `tasks`
- `algorithms`
- `storages`
- `hooks`

每个模块 YAML 现在都可以通过两种名字被引用：

- 文件名 stem
- 顶层 `export_name`

例如：

```yaml
name: satellite_greedy_impulse_v1
export_name: satellite_greedy_impulse_v1

blue_policy:
  module: demo_ext.blue_policies
  class: SatelliteGreedyImpulsePolicy
```

如果写了：

```yaml
export_name: my_greedy_blue
```

那么下面两种写法都可以成立：

- 用文件名引用
- 用 `my_greedy_blue` 引用

当前实现会在每次读取某个 group 时扫描该 group 下全部 YAML，并建立一个 group 内部注册表。

重名规则：

- 同一个 group 内，两个不同文件不能导出相同的 `export_name`
- 一个文件的 `export_name` 也不能和另一个文件名 stem 冲突
- 冲突时会直接报错，并指出冲突的两个文件

当前实现位置：

- [`../../src/application/services/config_service.py`](../../src/application/services/config_service.py)

## 3. 实验渲染顺序

实验渲染发生在：

- [`../../src/application/services/config_service.py`](../../src/application/services/config_service.py)

当前顺序可以概括为：

1. 读取 `.rayexp/project.yaml`
2. 读取实验文件 `experiments/*.yaml`
3. 根据实验里的模块引用加载：
   - `environment`
   - `task_definition`
   - `algorithm`
   - `storage`
   - `hooks`
   - `blue_policy` / `blue_policy_ref`
4. 如果环境配置里有 `simulation_ref`，继续加载对应 simulation 模块
5. 组装基础 `submitted_config`
6. 把项目工作区注入到 `runtime_extensions.workspaces`
7. 解析项目相对路径，比如：
   - `training.checkpoint_dir`
   - `storage.root_dir`
   - `artifact_storage.root_dir`
   - `job_store.root_dir`
8. 把实验文件里除保留字段外的覆盖项 merge 到 `submitted_config`
9. 展开 `experiment.sweep`
10. 对蓝方策略做 ref 解析和 materialize
11. 生成：
    - `submitted_config`
    - `effective_config`
    - `resolved_runtime`
    - `artifact_plan`
    - `variants`

需要注意：

- 渲染阶段不会只保留“原始 experiment 内容”
- 它会补出很多运行时字段，所以最终执行配置通常比实验文件大很多

## 4. `submitted_config` 和 `effective_config`

这两个字段很容易混淆。

### 4.1 `submitted_config`

它更接近“最终下发时的主配置”。

特点：

- 会去掉一部分仅用于渲染期保留的结构
- 蓝方策略在 `submitted_config` 中通常已经 materialize 到 `environment.agents.*`
- 某些 ref 字段不会再完整保留

### 4.2 `effective_config`

它更接近“完整展开后的解释结果”。

特点：

- 更适合排查“最终到底生效了什么”
- 往往会保留更多解释性字段
- 蓝方策略等高层结构通常还会保留，便于追踪来源

经验上：

- 想看最终执行参数，用 `effective_config`
- 想看实际提交给后端 job 的主结构，用 `submitted_config`

## 5. 环境、仿真、任务的边界

当前主链路推荐这样理解：

- `simulation`
  负责动力学、传播、轨道、组件、初始状态、传播后端等底层仿真参数
- `environment`
  负责环境入口类、wrapper、训练代理选择、多智能体环境开关等
- `task`
  负责奖励、终止、任务视角观测、成功条件等

当前环境配置常见写法：

```yaml
environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
simulation_ref: satellite_1v1_sensor_only_sparse_simulation
```

需要特别注意：

- `simulation_ref` 是从环境模块去引用 simulation 模块，不是实验直接引用
- `environment.simulation: {...}` 的语义是“覆盖 simulation 参数”
- `environment.environment` 才是环境入口定义

## 6. 蓝方策略解析链

实验中常见写法：

```yaml
experiment:
  blue_policy: satellite_greedy_impulse_v1
```

解析顺序：

1. 实验层通过 `blue_policy` / `blue_policy_ref` 选中一个蓝方策略模块
2. 读取 `configs/blue_policies/*.yaml` 或 `resources/default_config/blue_policies/*.yaml`
3. `blue_policy_service` 进行校验和展开
4. 最终把选中的蓝方 agent 注入为：
   - `module: src.impl.basic_policy`
   - `class: BasicPolicy`
   - `policy_module: ...`
   - `policy_class: ...`
5. 运行时由 `BasicPolicy` 动态加载真实项目策略实现

相关实现：

- [`../../src/application/services/blue_policy_service.py`](../../src/application/services/blue_policy_service.py)
- [`../../src/impl/basic_policy.py`](../../src/impl/basic_policy.py)

## 7. `storage` 相关层级怎么区分

当前最容易混淆的是下面几个配置。

### 7.1 `experiment.storage`

这是“任务结果文件真正落到哪里”的主配置。

例子：

- [`../../examples/stable_v2_demo/configs/storages/local_default.yaml`](../../examples/stable_v2_demo/configs/storages/local_default.yaml)
- [`../../examples/stable_v2_demo/configs/storages/minio_remote_242.yaml`](../../examples/stable_v2_demo/configs/storages/minio_remote_242.yaml)

它决定：

- checkpoint
- evaluation_results
- step_trace
- service/coordinator 日志
- `artifact_index.json`

最终是本地 filesystem、HTTP 文件服务，还是 MinIO / S3。

真正的布局和上传逻辑在：

- [`../../src/storage_utils.py`](../../src/storage_utils.py)

### 7.2 `system.artifact_storage`

这是项目级 artifact 存储规划信息。

它主要进入：

- 渲染结果里的 `artifact_plan`
- 项目级“本地路径 / 远程路径”说明

但当前真正控制某个 job 结果文件上传目的地的，仍然是 `experiment.storage`，不是它。

### 7.3 `system.artifact_policy`

这是策略语义层，例如：

- `local_only`
- `local_cache_and_remote_persist`

它表达“希望本地缓存还是远程持久化”的意图，主要用于 artifact plan 和系统层说明。

但实际上传结果文件时，仍然是按 `storage.resolved.backend` 执行。

### 7.4 `system.job_store`

它负责的是 job 状态和元数据持久化，不是 checkpoint 本身。

主要用途：

- `jobs status/result/logs` 能在 manager actor 刷新后继续恢复
- 建立 job 索引
- 支持按 job_id 查询历史任务

### 7.5 `system.ray.client_runtime_env.storage`

它负责的是 Ray Client 运行时环境包的远程存储。

主要对象是：

- 项目代码包
- 工作区 bundle
- 远端 actor/task 需要拉取的 runtime package

它不等于训练结果存储，也不等于 artifact 存储。

### 7.6 一句话区分

最实用的记法是：

- 想控制训练结果去哪：看 `experiment.storage`
- 想控制 job 状态恢复：看 `job_store`
- 想控制远程 Ray 运行代码包去哪：看 `client_runtime_env.storage`

### 7.7 `system.runtime_guards`

这是项目级运行保护配置。

它的作用不是自动改写实验参数，而是：

- 在实验 render 完成后，根据最终 `effective_config` 做风险分析
- 把分析结果补充到 `resolved_runtime`
- 根据项目策略决定：
  - 只返回 warning
  - 或直接拒绝提交

当前已经接入的是两类项目级保护：

```yaml
system:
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

当前支持的模式：

- `off`
  不检查
- `warn`
  超过阈值时，写入 `warnings`
- `strict`
  超过阈值时，写入 `errors` 并阻止 submit

当前 `parallelism` guard 会重点估算：

- `training.rllib.num_env_runners`
- `training.rllib.num_envs_per_env_runner`
- `environment.propagation_backend`
- `environment.propagation_workers`
- `environment.num_red / num_blue`
- `environment.red_names / blue_names`

它主要用于提前发现“外层 RLlib runner 并发”和“环境内部 Ray 并发”叠加过大这类问题。

当前 `active_jobs` guard 会在 submit 前检查当前项目已有的活跃任务数：

- 活跃状态默认按 `submitted / running / pausing / paused / canceling` 统计
- `max_active_jobs`
  提交后允许存在的活跃任务总数上限
- `max_running_jobs`
  提交后允许存在的运行中任务数上限
- `stale_after_seconds`
  对超过这个时间未更新的活跃任务，暂时按 stale job 忽略，并返回 warning

`progress_watchdog` 不在 render 阶段直接报错，它会在 submit 时下发到 `service.progress_watchdog`，由 job manager 在运行期消费：

- 当前默认只对 `train / train_and_evaluate` 生效
- 如果任务进入 `running` 后长时间没有任何可观察进度更新，会被自动标记为 `failed`
- 这样可以避免前一个卡死任务长期占住 manager / Ray actor，污染后续提交

## 8. 为什么有时结果里看到的是本地路径

如果你看到：

```text
./artifacts/exported/jobs/<job_id>/<task>/...
```

通常说明这次任务用的是本地 filesystem `storage`，例如：

```yaml
experiment:
  storage: local_default
```

如果想让结果进入 MinIO，实验必须显式选择 MinIO 类型的 storage 模块，例如：

```yaml
experiment:
  storage: minio_remote_242
```

在对象存储场景下，结果路径会尽量被改写为：

- 预签名 URL
- 或 `s3://bucket/key`

## 9. `sweep` 是怎么管理的

当前 `experiment.sweep` 会先在渲染阶段展开成多个 variant。

每个 variant 会带：

- `variant_index`
- `variant_name`
- `sweep_values`
- `submitted_config`
- `effective_config`

对应实现：

- [`../../src/application/services/sweep_service.py`](../../src/application/services/sweep_service.py)

当前提交行为需要特别注意：

- 一个 sweep 提交，不是一个统一的父 `job_id`
- 每个 variant 会单独提交成一个独立 job
- 因此最终会得到多个 `job_id`
- CLI / service 返回的是一个 batch 结果，其中 `items[*].job_id` 分别对应各个 variant

对应实现：

- [`../../src/application/services/execution_service.py`](../../src/application/services/execution_service.py)

所以如果一个 2 x 3 的 sweep 展开成 6 个 variant，当前就是 6 个独立 job。

## 10. `parallelism` 当前的真实状态

实验里可以写：

```yaml
parallelism:
  experiment_parallelism: 1
  training_parallelism:
    num_env_runners: 1
  simulation_parallelism:
    mode: local_process
```

但当前需要明确一个事实：

- `experiment.parallelism` 目前主要被渲染保留到：
  - `submitted_config.parallelism`
  - `resolved_runtime.parallelism`
- 当前主执行链路里，还没有看到一个统一消费器把它自动重写进训练器或环境执行参数

也就是说，`parallelism` 目前更接近：

- 声明式元信息
- 调度规划预留
- 未来统一资源层的入口

而不是“已经全链路强约束生效的开关”。

### 10.0 项目级 `runtime_guards.parallelism` 和实验级 `parallelism` 的区别

这两个名字很像，但职责不同：

- `experiment.parallelism`
  更偏实验层声明；当前真正已经落地执行的主要只有 `evaluation_parallelism`
- `system.runtime_guards.parallelism`
  是项目级保护规则；它不改变实验行为，只做风险检查

可以把它们理解成：

- `experiment.parallelism`
  我想怎么并行
- `system.runtime_guards.parallelism`
  项目允许我把并发拉到什么风险级别

### 10.1 目前真正有执行语义的并行字段

当前更可靠的执行字段通常仍然是：

- 训练侧：
  - `training.rllib.num_env_runners`
  - `training.rllib.num_envs_per_env_runner`
  - `training.rllib.num_cpus_per_env_runner`
  - `training.rllib.num_gpus`
  - `training.rllib.num_gpus_per_env_runner`
  - `training.rllib.num_learners`
  - `training.rllib.num_gpus_per_learner`
- 环境 / 仿真侧：
  - `environment.propagation_backend`
  - `environment.propagation_workers`
  - `environment.propagation_ray_remote_args`

需要明确：

- `parallelism.training_parallelism.num_env_runners`
  当前不会自动重写 RLlib 的 `training.rllib.num_env_runners`
- `parallelism.simulation_parallelism.mode`
  当前不会自动重写环境里的 `propagation_backend`

所以如果两边都写了，当前代码按下面优先级理解更准确：

1. 训练 runner 并行：看 `training.rllib.*`
2. 仿真传播并行：看 `environment.propagation_*`
3. `parallelism.*`
   当前主要用于声明、展示和未来统一调度入口，不是主执行消费端

### 10.2 `evaluation_parallelism` 当前如何生效

当前已经接入的最小实现是：

```yaml
parallelism:
  evaluation_parallelism:
    mode: threads
    num_workers: 4
```

当前行为：

- 只影响 `TrainingCoordinator.evaluate()`
- 会把 `n_episodes` 切成多个 batch，用本地线程并发执行
- 每个 worker 会基于当前模型 checkpoint 构建独立的推理实例
- 最终会聚合：
  - `episode_rewards`
  - `episode_lengths`
  - `episode_successes`
  - `mean_reward`
  - `success_rate`
  - `win_rate`

当前限制：

- 仅支持 `mode: threads`
- 如果启用了 `episode_callback`，例如 step-trace / Redis step 事件，worker 会把 step 事件发送到单独的 dispatcher 线程，再由 dispatcher 串行执行 callback
- 因此 callback 仍然保持串行安全，同时可以近实时输出；但跨 worker 的 step 事件顺序按实际到达顺序决定，不保证全局 episode 排序
- 当前 worker 会强制按 CPU 推理配置构建，避免并发评估重复占用训练 GPU

因此更准确的理解是：

- 它已经是“有执行语义”的配置
- 但目前仍是一个保守版本，重点先解决“n 轮评估可以并发”

### 10.3 为什么项目级并发 guard 是有必要的

一个常见误区是：

- 看到 `num_env_runners: 32`
- 就以为只会额外占用 32 个 CPU

但在卫星环境里，如果同时启用了：

- `environment.use_compute_graph_proxy: true`
- `environment.propagation_backend: ray_actors`
- `environment.propagation_workers: 4`

那么每个 env 实例内部还可能再创建自己的 Ray actor 池。

这时真正的压力来源是两层叠加：

- 外层 RLlib env runners
- 内层环境传播 Ray actors

项目级 `runtime_guards.parallelism` 的目标，就是在提交前先把这种组合风险提示出来。

### 10.4 `simulation_parallelism.mode` 当前有哪些可选项

就当前代码来说，真正有执行语义的是环境内部的 `propagation_backend`。

在卫星环境里，它支持的别名分三类：

第一类，本地同步执行：

- `thread`
- `threads`
- `local`
- `sequential`
- `sync`

这些值会被归一成“不启用 Ray remote”，也就是本地执行。

第二类，Ray actor 模式：

- `ray_actor`
- `ray_actors`
- `actor`
- `actors`
- `persistent_actor`
- `persistent_actors`

这些值会被归一成 `actors` 模式，表示复用持久 Ray actor。

第三类，Ray task 模式：

- `ray_tasks`

以及其他未命中特殊别名的值，当前都会落到默认的 Ray task 行为。

对应实现：

- [`../../src/envs/ob_gym_multi_satellite.py`](../../src/envs/ob_gym_multi_satellite.py)

### 10.4 `local_process` 目前是什么状态

当前代码里没有看到 `simulation_parallelism.mode: local_process` 被自动映射到 `propagation_backend`。

所以目前更准确的判断是：

- `local_process` 现在是一个约定性写法
- 但还不是一个已经在执行层严格消费的标准值

如果你需要明确控制卫星传播并行模式，目前更建议直接写环境 / 仿真实际使用的字段，例如：

```yaml
environment:
  propagation_backend: sequential
```

或者：

```yaml
environment:
  propagation_backend: ray_tasks
```

以及：

```yaml
environment:
  propagation_workers: 4
```

## 10.5 GPU 训练当前应如何配置

当前 `stable_v2_demo` 的 RLlib 训练主链仍运行在旧版 API stack 的本地算法模式上。

因此如果你想让训练真正使用 GPU，当前推荐写法是：

```yaml
training:
  rllib:
    num_env_runners: 2
    num_envs_per_env_runner: 2
    num_cpus_per_env_runner: 1

    num_gpus: 1
    num_gpus_per_env_runner: 0
    num_learners: 0
    num_gpus_per_learner: 0
```

这组值的含义是：

- `num_gpus: 1`
  让本地 RLlib algorithm 本体使用 1 张 GPU
- `num_gpus_per_env_runner: 0`
  rollout worker 不占 GPU
- `num_learners: 0`
  不启用新 API stack 的 learner actor
- `num_gpus_per_learner: 0`
  learner 侧不申请 GPU

为什么不能只写 learner 侧 GPU：

- 当前样例训练仍然是本地 algorithm 训练路径，不是分布式 learner 路径
- 如果把 GPU 都写在 `num_gpus_per_learner` 上，而 `num_learners=0`，训练侧实际上不会吃到这块 GPU
- 这也是之前“配置了 GPU 但训练看起来没用 GPU”的主要原因

### 10.5.1 当前这轮实际踩到的 GPU 坑

这轮排障里，真正导致 GPU 训练失败的还有两类问题。

第一类，训练 batch 中混入字符串 / object 列：

- 环境 `info` 里带了字符串字段，例如：
  - `red_reward_mode`
  - `action_mode`
  - `observation_mode`
  - 以及嵌套的 agent name
- RLlib old-stack multi-GPU 路径在把 batch 转成 torch tensor 时会报：
  - `can't convert np.ndarray of type numpy.str_`

当前修复策略是：

- 训练路径默认不把环境 `info` 送入 RLlib batch
- 同时在 postprocess 阶段剔除 `SampleBatch.INFOS`
- 评估路径仍然保留 `info`，避免影响 step trace 和结果分析

第二类，远端 manager 继续跑旧代码：

- 之前 detached manager 的代码版本指纹没有覆盖 `rllib_env.py` / `rllib_rl.py` / `training_coordinator.py`
- 结果是本地已经修了训练逻辑，但远端 manager 仍可能继续执行旧版本

当前修复后，manager code version 已覆盖这些训练核心文件。

### 10.5.2 如何确认 GPU 真的生效

推荐不要只看 YAML。

更稳妥的检查方式是查看 job snapshot / result 中的 `resolved_runtime.ray`：

- `effective_num_gpus`
- `inner_uses_gpu`
- `inner_uses_local_algorithm_gpu`

例如这轮实际跑通的 job 中，已经看到：

- `effective_num_gpus = 1.0`
- `inner_uses_gpu = true`
- `inner_uses_local_algorithm_gpu = true`

如果这些字段仍然是 `0` 或 `false`，通常说明：

- GPU 配置写错了
- 资源策略没有推断到外层 actor
- 或当前训练并不是你以为的那条 RLlib GPU 路径

## 11. 常见排查顺序

如果你看到“配置写了但没生效”，建议按下面顺序排查：

1. 先看 `rayexp config render <experiment> --view full`
2. 确认字段最终落在：
   - `submitted_config`
   - `effective_config`
   - `resolved_runtime`
3. 判断它是：
   - 运行主配置
   - 仅解释性字段
   - 仅 artifact plan
   - 仅系统级存储规划
4. 再确认是否存在真正的执行消费端

经验上，很多“看起来配置了却不生效”的问题，本质上都是：

- 写到了元信息层
- 但没有对应执行消费器

## 12. 推荐实践

- 模块引用优先使用 `export_name`，不要依赖文件名偶然一致
- 需要远程结果持久化时，优先先确认 `experiment.storage`，不要只看项目级 `artifact_storage`
- 用 `sweep` 时默认按“多个独立 job”理解，不要假设只有一个父 `job_id`
- `evaluation_parallelism` 现在已经会驱动评估并发；但 `simulation_parallelism` 仍然不要默认它已经自动驱动环境内部并行
- 真正影响环境传播并行时，优先看 `simulation.propagation_backend`
