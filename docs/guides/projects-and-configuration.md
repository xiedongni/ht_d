# 项目与配置

本文档说明 CLI 用户如何理解项目目录、配置体系，以及项目工作台是如何自动进入 Ray 运行时的。

如果你需要更细的“配置到底怎么解析、哪些字段只是声明、哪些字段真的驱动执行”的参考，请继续看：

- [`config-resolution-reference.md`](config-resolution-reference.md)

## 1. 项目目录是什么

在当前主系统中，用户不是围绕一份临时 JSON 工作，而是围绕一个本地项目目录工作。

当前已实现的推荐结构：

```text
project-root/
  .rayexp/
  configs/
  experiments/
  src/
  resources/
  outputs/
  artifacts/
```

含义：

- `.rayexp/`
  项目级系统配置和状态
- `configs/`
  可复用模块定义
- `experiments/`
  每次实验的装配定义
- `src/`
  Python 源码
- `resources/`
  非 Python 资源
- `outputs/`
  本地输出
- `artifacts/`
  artifact 缓存和索引

## 2. 配置的三层结构

CLI 用户需要理解三层配置：

### 2.1 系统配置

描述项目如何运行。

典型内容：

- 项目默认 Python / conda 环境
- Ray 地址
- 默认执行模式
- 默认 artifact 策略
- 默认日志策略
- 可选的 TensorBoard 导出策略

### 2.2 模块配置

描述有哪些可复用部件可选。

典型模块：

- 环境入口
- 可选仿真
- 任务
- 算法
- 存储
- Hook

### 2.3 实验配置

描述这次实验如何组合模块。

典型内容：

- 任务类型
- 选用哪个仿真环境
- 选用哪个任务
- 选用哪个算法
- 做哪些覆盖

## 3. 为什么环境要拆成仿真环境和任务

这是当前主配置模型最重要的变化之一。

推荐理解：

- 仿真环境负责世界演化、传播、组件、约束
- 任务负责目标、奖励、终止、动作和任务视角观测

这样可以让同一个仿真环境支持多个任务，而不必不断复制环境配置。

同时也要区分两类环境：

- 自包含环境
  例如计数器环境、外部库适配环境，这类环境只需要 `environment.module/class`
- 仿真驱动环境
  例如卫星对抗环境，这类环境除了环境入口，还要引用 `simulation_ref`

## 4. 当前渲染结果会自动补什么

当前实验渲染不仅会组合模块配置，还会自动补两类运行时信息：

- 项目内相对路径会被解析成绝对路径
  例如 `training.checkpoint_dir`、`storage.root_dir`
- 项目工作台会被注入到 `runtime_extensions.workspaces`
  这样 managed job actor 和 Ray 侧训练 worker 都能拿到：
  - `src/` 下的自定义 Python 包
  - `resources/data/` 下的数据文件
  - `resources/bin/`、`resources/lib/` 下的脚本和本地库

当前默认会生成一个工作台描述：

```yaml
runtime_extensions:
  workspaces:
    - name: stable_v2_demo
      uri: file:///abs/path/to/project
      python_paths: ["src"]
      add_to_pythonpath: true
      runtime_env:
        working_dir: true
        py_modules: true
```

## 5. 用户应该改哪些文件

日常最常修改的通常是：

- `configs/environments/*.yaml`
- `configs/simulations/*.yaml`
- `experiments/*.yaml`
- `configs/tasks/*.yaml`
- `configs/algorithms/*.yaml`

通常不需要频繁修改：

- `.rayexp/project.yaml`

因为系统配置更适合通过 CLI 交互式维护。

需要明确一个边界：

- 当前主运行链路只读取项目目录下的 `.rayexp/`、`configs/` 和 `experiments/`
- 仓库根目录历史遗留的 `configs/` 与 `src/entry.py` 属于旧入口链路，不参与当前项目化实验渲染
- 如果项目内外同时存在同名配置，当前主运行链路只认当前项目目录下的文件

但有一个例外值得显式配置：

- `system.python`

当项目需要本地 direct 模式或本地常驻 Ray 时，建议为项目声明固定 Python 环境，例如：

```yaml
system:
  python:
    executable: ""
    conda_env: marl_ray_310
```

用途：

- `rayexp ray start-local` 会在项目指定环境中启动本地 Ray
- `rayexp run` 在当前 shell Python 不匹配时，会自动重进到项目指定环境
- 可以避免“CLI 在 base，但项目依赖只装在 3.10 环境里”这种隐蔽故障

如果希望把实验结果和文本日志补充导入 TensorBoard，也可以在实验层或算法层补充：

```yaml
logging:
  tensorboard_export:
    enabled: true
    include_training_history: true
    include_evaluation_results: true
    include_evaluation_metrics: true
    include_episode_rewards: true
    include_episode_lengths: true
    include_episode_successes: true
    include_text_logs: true
    max_episode_points: 200
```

语义：

- `enabled`
  打开结果导出扩展
- `include_training_history`
  把 `training_history.json` 导入为 `import/train/*` 标量
- `include_evaluation_results`
  把评估结果导入为 `import/eval/*` 摘要与常见指标
- `include_evaluation_metrics`
  把评估扩展指标导入为标量，例如 `std_reward`、`max_reward`
- `include_episode_rewards`
  把每个回合累计奖励导入为 `import/eval/episode_reward`
- `include_episode_lengths`
  把每个回合长度导入为 `import/eval/episode_length`
- `include_episode_successes`
  把每个回合成功标记导入为 `import/eval/episode_success`
- `include_text_logs`
  把 service/coordinator 文本日志导入为 TensorBoard text 面板
- `max_episode_points`
  限制 episode 级序列导出的点数

该扩展是可选的。没有 `SummaryWriter` 依赖时，训练和评估仍会正常执行，只会跳过导出。

更完整的说明见：

- [docs/tensorboard_logging_guide_20260412.md](/workspace/RayRL_2/HT-EXP/docs/tensorboard_logging_guide_20260412.md)

## 6. 推荐命令

查看项目：

```bash
rayexp status
rayexp inspect
```

校验配置：

```bash
rayexp config validate experiments/train_demo.yaml
```

查看渲染结果：

```bash
rayexp config render experiments/train_demo.yaml
```

## 7. 参数矩阵 sweep

如果一个实验需要在同一份实验文件中展开多组参数组合，可以在 `experiment.sweep` 下声明参数矩阵。

设计约束：

- `sweep` 只对显式声明的参数生效
- 普通配置里的列表值仍然按普通列表处理，不会自动展开
- 展开路径使用“渲染后的配置”点路径，例如 `training.total_timesteps`
- 每个 sweep 维度都必须使用显式描述符，避免和“字段本身就是列表值”的场景冲突

示例：

```yaml
name: train_chase_grid

experiment:
  task: train
  environment: orbital_satellite_base
  task_definition: chase_capture
  algorithm: rllib_ppo
  storage: local_default
  sweep:
    training.total_timesteps:
      kind: values
      values: [200000, 400000]
    environment.task.reward.capture_bonus:
      kind: range
      start: 10
      stop: 30
      step: 10
```

上面的配置会展开为 2 x 3 = 6 个变体，并按笛卡尔积逐个提交。

样例项目中也提供了一个可直接参考的实验文件：

- [`examples/stable_v2_demo/experiments/train_demo_sweep.yaml`](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/experiments/train_demo_sweep.yaml)

支持的 sweep 写法：

- 显式 values：
  `training.lr: { kind: values, values: [0.0001, 0.0003] }`
- 范围迭代：
  `training.train_batch_size: { kind: range, start: 1024, stop: 4096, step: 1024 }`
- 如果目标字段本身是列表，也使用 `kind: values`，并把每个候选列表放进 `values` 中

范围迭代当前采用闭区间语义，即如果步长刚好命中 `stop`，则会包含 `stop`。

## 8. 推荐实践

- 系统级默认值放在项目系统配置里
- 仿真环境、任务、算法尽量模块化
- 实验配置尽量保持薄，只做组合和局部覆盖
- 不要把所有细节都堆到单个实验文件里
- 如果实验依赖项目内自定义源码或本地资源，优先放到 `src/` 和 `resources/` 下，让系统自动识别
- 如果需要做参数网格实验，优先使用 `experiment.sweep`，不要把正常列表字段误用成展开维度
- 纯环境不要为了“形式统一”额外创建空的 `simulation` 文件；只有当环境确实依赖底层仿真层时再拆出 `configs/simulations/`
