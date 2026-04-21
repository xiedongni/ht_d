# 并行化模块设计

## 1. 目标

当前系统需要把并行化从“若干零散参数”提升为一个清晰的设计模块。

原因是当前系统中可能同时存在多层并行：

- 多实验并行
- 多任务并行
- 多轮评估并行
- 多环境并行
- 环境内部并行
- 环境图计算或传播并行

如果不把这些层次明确区分，后续资源调度、性能优化和用户配置都会越来越混乱。

## 2. 并行化的层次

建议至少明确五层。

### 2.1 实验级并行

指多个实验实例同时运行。

典型来源：

- sweep
- variants
- 多用户任务并发

### 2.2 任务级并行

指多个独立 job 同时调度。

例如：

- 一个训练任务
- 一个评估任务
- 一个推理任务

同时存在。

### 2.3 回合级并行

主要用于评估阶段。

例如：

- 多轮评估分发到多个 worker
- 多个 episode 并行执行

这是你提到的“多轮评估并行化”的核心位置。

### 2.4 环境级并行

指多个环境实例并行。

例如：

- `n_envs`
- `num_env_runners`
- `num_envs_per_env_runner`

这是强化学习训练中最常见的一层并行。

### 2.5 环境内部并行

指单个环境内部还存在并行工作。

例如：

- 传播计算并行
- 图节点并行
- 多智能体观测并行
- 多卫星传播并行

这是目前多星图环境里最容易复杂化的一层。

## 3. 为什么要单独做并行化模块

如果不单独设计，并行参数会分散在：

- Ray 资源配置
- 算法配置
- 环境配置
- 任务配置
- 实验配置

用户很难知道：

- 到底是哪一层在并行
- 并行度由谁控制
- 性能瓶颈在哪一层

因此建议：

- 并行化本身作为一个独立设计主题
- 在配置模型中有明确位置
- 在执行层中有统一的资源决策逻辑

## 4. 推荐设计方式

建议把并行相关配置按层次拆开，而不是只给一个总的“并行数”。

例如逻辑上区分：

- `experiment_parallelism`
- `evaluation_parallelism`
- `training_parallelism`
- `environment_parallelism`
- `simulation_parallelism`

## 5. 多轮评估并行

多轮评估应被视为单独模块，而不是训练并行的附属参数。

建议考虑：

- 是否允许多个 episode 并行
- 是否允许多个评估 worker 并行
- 是否结果按顺序聚合
- 是否支持 step 级数据流式汇总

这部分尤其影响：

- 评估耗时
- Redis / Hook 数据输出
- 评估结果聚合结构

## 6. 多环境并行

这部分主要由训练算法和 Ray 资源共同决定。

建议显式区分：

- 算法期望的环境并行度
- 实际 Ray 可调度并行度
- 环境内部传播并行度

否则容易出现：

- 表面配置了很多环境
- 实际瓶颈卡在环境内部传播

## 7. 环境内部并行

环境内部并行应作为环境实现能力单独表达。

建议至少区分：

- 顺序执行
- 本地线程 / 进程
- Ray tasks
- Ray actors
- 图计算并行

这部分和仿真环境本身强相关，不应混进任务配置里。

## 8. 与资源调度的关系

并行化模块最终必须与资源模块联动。

因为每一层并行都会影响：

- CPU 使用
- GPU 使用
- 内存占用
- Ray actor / task 数量

因此执行服务层应至少能回答：

- 当前并行度配置来自哪一层
- 最终生效并行度是多少
- 哪些并行配置被资源限制裁剪了

## 9. 推荐结论

建议在当前系统中把并行化视为独立模块设计，而不是若干散落参数。

重点要明确：

- 哪一层并行解决什么问题
- 哪一层并行由谁配置
- 哪一层并行由谁执行
- 哪一层并行受资源策略限制

后续实现时，可以先不一次做全，但文档和配置模型必须先把这些层次区分出来。

## 10. 当前落地状态

截至当前版本，几个常见并行层的状态如下：

- `training_parallelism`
  当前主要仍是声明层；RLlib 训练真正消费的仍是 `training.rllib.*`
- `evaluation_parallelism`
  已接入 `TrainingCoordinator.evaluate()`，当前支持本地线程并发 episode batch
- `simulation_parallelism`
  仍主要是声明层；环境内部真正有执行语义的仍是环境 / 仿真配置里的传播字段
- `system.runtime_guards.parallelism`
  已接入项目级运行保护；当前用于并发风险估算和 submit 前校验，不自动改写实验行为

评估并行的最小可用配置示例：

```yaml
parallelism:
  evaluation_parallelism:
    mode: threads
    num_workers: 4
```

当前限制：

- 仅支持 `threads`
- 如果开启了 step trace / episode callback，worker 不会直接并发执行共享 callback；而是把 step 事件投递给单独的 dispatcher 线程，由 dispatcher 串行调用 callback
- 因此 callback 仍然是串行安全的，同时可以近实时输出 step 事件；但跨 worker 的事件顺序是按实际到达 dispatcher 的时间决定的，不保证按 episode 全局排序

## 11. 当前版本的实际生效接口

这一节只描述“当前代码已经真正消费”的字段。

### 11.0 项目级并发保护

当前项目配置可以写：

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

它的语义是：

- `off`
  不检查
- `warn`
  超过阈值时返回 warning
- `strict`
  超过阈值时直接拒绝提交

这里的估算重点不是单纯看 `num_env_runners`，而是同时考虑：

- 外层 `training.rllib.num_env_runners`
- 外层 `training.rllib.num_envs_per_env_runner`
- 内层 `environment.propagation_backend`
- 内层 `environment.propagation_workers`
- 环境里的 agent 数量估算

也就是说，它是一个“风险检查入口”，不是“自动降级并发策略”的入口。

其中另外两项的语义是：

- `system.runtime_guards.active_jobs`
  在 submit 前统计当前项目已有的活跃 job，避免前面卡住的 job 把后续提交持续拖死
- `system.runtime_guards.progress_watchdog`
  在 job 真正跑起来后，监控 `running` 状态下是否长期没有进度变化；超时后自动标记失败并回收 actor

### 11.1 训练并行

当前 RLlib 训练真正读取的是：

- `training.rllib.num_env_runners`
- `training.rllib.num_envs_per_env_runner`
- `training.rllib.num_cpus_per_env_runner`
- `training.rllib.num_gpus`
- `training.rllib.num_gpus_per_env_runner`
- `training.rllib.num_learners`
- `training.rllib.num_gpus_per_learner`

对应实现：

- `src/impl/rllib_rl.py`
- `src/ray_manager.py`

需要特别注意：

- `parallelism.training_parallelism.num_env_runners` 当前不会自动覆盖 `training.rllib.num_env_runners`
- 因此如果这两处同时写了不同值，真正决定 RLlib 行为的是 `training.rllib.num_env_runners`

### 11.2 仿真并行

当前卫星环境内部传播真正读取的是：

- `environment.propagation_backend`
- `environment.propagation_workers`
- `environment.propagation_ray_remote_args`

对应实现：

- `src/envs/ob_gym_multi_satellite.py`

这意味着：

- `parallelism.simulation_parallelism.mode` 当前不会自动映射成 `propagation_backend`
- `parallelism.simulation_parallelism` 更像“调度层意图声明”，不是环境执行层的直接开关

### 11.3 实验并行

`parallelism.experiment_parallelism` 当前也没有进入单个训练 job 的主执行链。

更准确地说，它现在主要用于：

- 配置渲染保留
- `resolved_runtime.parallelism` 展示
- 未来统一调度层预留

它不会自动让一个普通 `rayexp run <experiment>` 在内部并发多个训练 job。

### 11.4 推荐写法

如果你当前关注的是“这版代码到底怎么写才会生效”，推荐按下面理解：

- 训练环境 runner 数量：写 `training.rllib.num_env_runners`
- 仿真传播模式：写 `environment.propagation_backend`
- 仿真传播 worker 数量：写 `environment.propagation_workers`
- 评估 episode 并行：写 `parallelism.evaluation_parallelism`

也就是说，`parallelism` 当前真正已经落地执行的，只有 `evaluation_parallelism`。

补充一点：

- 如果你担心某个实验把 `num_env_runners` 和 `ray_actors` 同时拉得太高
- 不建议直接在系统层偷偷把它改成 `sequential`

更合理的方式是：

- 让实验自己显式决定怎么并行
- 项目级 `system.runtime_guards.parallelism` 只负责做风险提示或阻止明显危险的组合
