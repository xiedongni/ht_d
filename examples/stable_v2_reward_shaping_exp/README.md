# Project Workspace Demo

这个样例项目用于演示当前项目化 CLI 的完整最小工作流。

与奖励塑形相关的完整训练流程、配置写法和实测结果，见：

- [docs/reward_shaping_pipeline.md](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/docs/reward_shaping_pipeline.md)

项目目录最初通过 CLI `init` 生成，再补入样例配置与自定义代码。

覆盖内容：

- 项目初始化与接管后的目录结构
- `inspect` / `doctor`
- `config list` / `config show`
- `experiment list` / `experiment describe` / `experiment clone`
- `config validate` / `config render`
- `run`
- `run` + TensorBoard + step trace hook
- `jobs status` / `jobs logs` / `jobs result` / `jobs cancel` / `jobs list`
- `artifacts list` / `artifacts pull`

同时这个样例也演示了项目内自定义源码和资源的使用：

- `src/demo_ext/`
  自定义环境与辅助模块
- `src/demo_ext/custom_ppo.py`
  项目内自定义 PPO 算法
- `src/demo_ext/blue_policies.py`
  项目内蓝方策略实现示例，供 `experiment.blue_policy` 模块化引用
- `src/demo_ext/dependencies.py`
  第三方 Python 库、脚本资源和 native library 的装配示例
- `resources/data/env_defaults.yaml`
  环境静态数据
- `resources/bin/demo_tool.sh`
  本地工具脚本
- `resources/bin/build_demo_native.sh`
  demo native library 构建脚本
- `resources/lib/demo_native.c`
  demo native library 源码，运行时会编译成平台相关共享库

其中 `src/demo_ext/demo_env.py` 会使用：

- 第三方 Python 库 `numpy`
- 第三方 Python 库 `yaml`
- Python 标准库 `ctypes`
- 本地辅助模块 `demo_ext.dependencies`
- 本地数据文件
- 本地脚本资源
- 本地 native library 资源

当前 native library 示例会在第一次运行时自动构建：

- Linux: `outputs/native/libdemo_native.so`
- macOS: `outputs/native/libdemo_native.dylib`

`DemoCounterEnv.reset()/step()` 返回的 `info` 中会附带：

- `nativeLibraryPath`
- `nativeLibraryMessage`
- `nativeAddInputs`
- `nativeAddResult`

其中 `nativeAddResult` 来自 native library 导出的 `demo_add(int a, int b)`：

- `reset()` 阶段固定调用 `demo_add(1, 3)`，所以结果是 `4`
- `step()` 阶段调用 `demo_add(step_index, action)`，因此结果会随 step/action 变化

如果项目内源码、脚本资源、native library 源码已经修改，但持久本地 Ray 仍然返回旧结果，可以执行：

```bash
rayexp project reload-runtime --json
```

这个命令会：

- 清理项目运行态缓存
- 清理 remote workspace 本地缓存
- 清理项目下自动生成的 `outputs/native/`
- 对本地持久 Ray 执行 `stop-local -> start-local -> warmup`

如果当前配置的是远程 Ray，它不会直接重启远程集群，只会清理本地缓存并重新 warmup。

## 快速运行

在项目根目录执行：

```bash
source scripts/rayexp-activate.sh examples/stable_v2_demo
rayexp inspect --json
rayexp doctor --json
rayexp config list --json
rayexp config render experiments/train_demo.yaml
rayexp run experiments/train_demo.yaml
rayexp run experiments/train_eval_demo.yaml
rayexp config render experiments/train_eval_custom_ppo_demo.yaml
rayexp run experiments/train_eval_custom_ppo_demo.yaml
rayexp config render experiments/train_eval_native_dependency_demo.yaml
rayexp run experiments/train_eval_native_dependency_demo.yaml
rayexp config render experiments/train_eval_step_trace_demo.yaml
rayexp run experiments/train_eval_step_trace_demo.yaml
rayexp config render experiments/train_eval_satellite_step_trace_demo.yaml
rayexp run experiments/train_eval_satellite_step_trace_demo.yaml
```

训练提交后，使用返回的 `job_id` 查询：

```bash
rayexp jobs status <job_id>
rayexp jobs logs <job_id> --json
rayexp jobs result <job_id> --json
rayexp artifacts list <job_id> --json
```

`train_demo.yaml` 训练成功后，产物会写到：

- `artifacts/exported/jobs/<job_id>/train/checkpoints/`
- `artifacts/exported/jobs/<job_id>/train/logs/`
- `artifacts/exported/jobs/<job_id>/train/artifact_index.json`

`train_eval_demo.yaml` 会额外生成：

- `artifacts/exported/jobs/<job_id>/train_and_evaluate/evaluation/evaluation_results.json`

`train_eval_custom_ppo_demo.yaml` 额外演示：

- 算法配置指向项目内源码 `demo_ext.custom_ppo.DemoCustomPPO`
- 不依赖 `src.impl.rllib_rl.RLlibRL`
- 训练完成后同样会生成 checkpoint、训练历史和评估结果

`train_eval_native_dependency_demo.yaml` 额外演示：

- 自动编译并加载项目内 native library
- 在评估 step trace 中保留 `nativeLibraryMessage`、`nativeAddResult`
- 适合直接验证脚本资源和共享库资源是否随项目一起生效

提交完成后，可以直接查看 step trace：

```bash
rayexp jobs step-trace <job_id> --json
rayexp jobs step-trace <job_id> --episode 1 --start-step 1 --end-step 4 --limit 10 --json
```

常用筛选参数：

- `--episode`：只看某一回合
- `--start-step`：起始步，包含该步
- `--end-step`：结束步，包含该步
- `--limit`：最多返回多少条记录，默认 `20`
- 如果当前 Ray 任务管理器里已经查不到旧任务，但本地 `artifact_index.json` 和 `evaluation_steps.jsonl` 仍然存在，CLI 会自动回退到本地 artifact 读取

`train_eval_step_trace_demo.yaml` 会额外生成：

- `artifacts/exported/jobs/<job_id>/train_and_evaluate/logs/tensorboard/`
- `artifacts/exported/jobs/<job_id>/train_and_evaluate/evaluation/evaluation_steps.jsonl`
- `evaluation_results.json` 中的 `step_trace.path` 和 `step_trace.records`
- step trace 中的 `info.hook_data.attitude.body_axes_ref`

`train_eval_satellite_step_trace_demo.yaml` 是真实卫星环境版本，额外演示：

- 使用 `src.envs.ob_gym_multi_satellite.MultiAgentOrbitalSatelliteGraphEnv`
- 1v1 追击环境的本地 CLI 装配方式
- 卫星配置中的 `body_quaternion` / `sensor_quaternion`
- 评估 step trace 中通过 hook 计算本体系三轴在参考系下的方向
- 示例环境已调整为更长 episode 和更适合 PPO 学习的奖励权重，便于得到非零胜率

## 本地 CLI 版本

本地 CLI 版本就是这个样例项目本身，默认使用 `.rayexp/project.yaml` 中的 `direct` 模式。

当前样例也遵循新的 CLI 项目默认约定：

- `system.execution.direct.persistent_client=true`
- `system.execution.daemon.enabled=true`
- `system.execution.daemon.auto_start=true`
- `system.job_store.root_dir=./artifacts/job_store`
- `system.job_store.index.root_dir=./artifacts/job_store/index`

如果项目要连接远程 Ray 集群，当前推荐的方式不是把 CLI 长时间保持在一次性直连上，而是先启动项目级 daemon：

```bash
rayexp ray status --json
rayexp daemon start --json
rayexp daemon status --json
```

这样做的意义是：

- CLI 和 HTTP 复用同一套本地 service 后端
- `run` / `jobs` / `artifacts` 可以跨 CLI 进程继续查询
- daemon 的 Ray 预热状态会持续记录在 `daemon health` 里

如果实验会引用项目内模块，例如：

- `demo_ext.blue_policies`
- `demo_ext.env_wrappers`

那么不要在实验里把 `runtime_extensions.workspaces` 显式写成空列表。`workspaces: []` 只适合代码已经预装到 HTTP 服务和 Ray 集群环境里的场景；否则本地 daemon 校验和远端运行都无法导入这些项目模块。

当项目已经开启 `system.execution.direct.persistent_client=true` 后，上述命令在 direct 模式下会自动走 daemon；如果 daemon 尚未运行且 `daemon.auto_start=true`，CLI 会先自动启动它。

完成实验后可以关闭：

```bash
rayexp daemon stop --json
```

推荐两种进入方式。

方式一：直接进入激活 shell。

```bash
python -m src.cli.app --project-dir examples/stable_v2_demo activate
```

方式二：在当前 shell 中激活。

```bash
source scripts/rayexp-activate.sh examples/stable_v2_demo
```

激活之后，直接使用：

```bash
rayexp run experiments/train_eval_step_trace_demo.yaml
```

这个实验会组合下面几个模块配置：

- 环境: `configs/environments/demo_counter_env.yaml`
- 任务: `configs/tasks/demo_reward_task.yaml`
- 算法: `configs/algorithms/rllib_ppo_tiny_tensorboard.yaml`
- Hook: `configs/hooks/quaternion_body_axes_step_trace.yaml`
- 存储: `configs/storages/local_default.yaml`

真实卫星版本使用：

- 仿真: `configs/simulations/satellite_1v1_step_trace_simulation.yaml`
- 环境: `configs/environments/satellite_1v1_step_trace_env.yaml`
- 蓝方策略: `configs/blue_policies/satellite_greedy_impulse_v1.yaml`
- 任务: `configs/tasks/satellite_capture_eval_task.yaml`
- 算法: `configs/algorithms/rllib_ppo_satellite_step_trace_demo.yaml`
- Hook: `configs/hooks/quaternion_body_axes_step_trace.yaml`
- 存储: `configs/storages/local_default.yaml`

其中卫星样例已经采用新的拆分方式：

- `configs/simulations/`
  保存卫星动力学、轨道、推进器、传感器、初始状态等仿真参数
- `configs/environments/`
  只保留环境入口和可选的 `simulation_ref`
- 当前样例中的卫星环境都已经迁移到这套结构，包括远程 MinIO/HTTP 存储样例、reward study 样例和 sensor-only curriculum 样例

与之对应，`demo_counter_env.yaml` 展示的是另一类“自包含环境”：

- 顶层直接定义 `environment`
- 不依赖独立 `simulation` 模块
- 适合计数器、第三方环境适配器、纯包装环境等场景

需要明确一个边界：

- 本样例项目运行时只使用项目目录下的 `configs/` 和 `experiments/`
- 仓库根目录历史遗留的 `configs/` 与 `src/entry.py` 不参与这个样例的主运行链路
- 卫星样例里的蓝方策略不再写死在 `simulation.agents`，而是由 `experiment.blue_policy` 在渲染阶段自动生成运行时 `environment.agents`

## Reward Shaping

当前样例项目已经补入一个项目内奖励塑形扩展库：

- `src/demo_ext/reward_shaping/`

这一版遵循两个约束：

- 默认链路不变，不启用配置时不会影响现有训练/评估
- 奖励塑形逻辑不塞进环境本体或算法本体，而是挂在训练智能体视角的单智能体 adapter 后面

### 目录与职责

- `adapter.py`
  项目内单智能体 adapter，负责在 `SingleAgentRLlibAdapter` 外层装配后置 wrapper
- `collector.py`
  轨迹采集器与采集 wrapper，输出项目自有离线数据集格式
- `dataset.py`
  读取采集后的 `manifest.json + episodes/*.npz`
- `algorithms/top.py`
  当前接入的第一个奖励塑形算法实现，包括离线 trainer 和在线 runtime
- `train_artifact.py`
  从采集数据训练 shaping artifact 的命令入口

### 数据采集

如果只是直接在环境里打开采样 wrapper，可以继续使用这个基础实验：

```bash
rayexp run experiments/train_sensor_only_sparse_collect_reward_dataset.yaml
```

它会使用环境配置：

- `configs/environments/satellite_1v1_sensor_only_sparse_collect_dataset_env.yaml`

采集输出默认落在：

```bash
outputs/reward_shaping/datasets/satellite_sensor_only_sparse/default/
```

目录格式：

- `manifest.json`
- `episodes/episode_000000.npz`
- `episodes/episode_000001.npz`

每个 episode 文件里当前包含：

- `observations`
- `actions`
- `rewards`
- `terminated`
- `truncated`

如果希望显式复用一个已经训练好的策略 checkpoint 来采样离线数据，推荐改用：

```bash
rayexp run experiments/collect_sensor_only_sparse_top_dataset.yaml
```

这个实验内部使用 `PolicyTrajectoryCollectorAlgorithm`，可以通过配置里的 `training.model_path` 指向任意训练产物。

### 训练 Artifact

采集完数据后，执行：

```bash
PYTHONPATH=examples/stable_v2_reward_shaping_exp/src:$PYTHONPATH \
python -m demo_ext.reward_shaping.train_artifact \
  --dataset-dir examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/datasets/satellite_sensor_only_sparse/default \
  --output-dir examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/artifacts/satellite_sensor_only_sparse/default \
  --algorithm top \
  --config-json '{"device":"cpu","representation_epochs":20,"subgoal_epochs":20,"batch_size":512,"latent_dim":64}'
```

输出默认包含：

- `representation.pt`
- `subgoal.pt`
- `artifact_manifest.json`

`artifact_manifest.json` 会记录：

- `representation_checkpoint`
- `subgoal_checkpoint`
- `dataset_dir`
- `state_dim`
- `action_dim`
- `target_space`
- `trainer_config`

### 在线启用 Shaping

训练好 artifact 后，可以直接使用样例实验：

```bash
rayexp run experiments/train_eval_sensor_only_sparse_lstm_top_shaping.yaml
```

对应环境配置：

- `configs/environments/satellite_1v1_sensor_only_sparse_top_shaping_env.yaml`

在线 shaping 的关键配置在环境块里的 `reward_shaping`：

- `algorithm: top`
- `artifact_path`
- `gamma`
- `beta`
- `beta_start`
- `beta_warmup_steps`
- `phi_cap`
- `subgoal_update_interval`

### Plan 编排

现在也可以把 `baseline -> collect -> artifact -> shaping` 写成一个计划顺序执行：

```bash
rayexp plan run plans/top_reward_shaping_pipeline.yaml
```

计划顶层现在支持 `inputs`，所以也可以直接覆盖默认训练步数或采样量：

```bash
rayexp plan run plans/top_reward_shaping_pipeline_debug.yaml \
  --input baseline_total_timesteps=2048 \
  --input shaped_total_timesteps=1024 \
  --input dataset_num_episodes=64
```

常用查询命令：

```bash
rayexp plan status <plan_run_id>
rayexp plan logs <plan_run_id>
rayexp plan result <plan_run_id>
```

默认示例计划文件：

- `plans/top_reward_shaping_pipeline.yaml`

计划里支持两类依赖传递：

- `bindings`
  把上一步输出绑定到下一步配置，例如把 baseline 的 `checkpoint_path` 注入采样任务的 `training.model_path`
- `outputs`
  从 job 结果里提取稳定字段，例如 `result.checkpoint_path`

`plan_ref` 和 step 内部的 `experiment_ref` 都支持：

- 本地路径
- `http://` / `https://`
- `s3://`

### 扩展约定

为了尽量遵守开闭原则，当前抽象只保留了三类最小接口：

- `StateAdapter`
- `TrajectoryCollector`
- `RewardShapingRuntime`

如果后续要接别的奖励塑形算法，优先做法是：

1. 实现新的 runtime/trainer
2. 复用现有 adapter 和通用 wrapper
3. 在 `factory.py` 里注册内建算法，或者直接使用自定义组件配置

蓝方策略相关的当前推荐入口：

- 项目内策略实现：`src/demo_ext/blue_policies.py`
- 蓝方策略模块配置：`configs/blue_policies/satellite_greedy_impulse_v1.yaml`
- 随机基线：`configs/blue_policies/satellite_random_impulse_v1.yaml`
- 侧向逃逸：`configs/blue_policies/satellite_tangential_escape_v1.yaml`
- 交替机动：`configs/blue_policies/satellite_zigzag_escape_v1.yaml`
- 速度感知逃逸：`configs/blue_policies/satellite_velocity_aware_escape_v1.yaml`
- 距离切换：`configs/blue_policies/satellite_distance_switch_v1.yaml`
- 组合策略：`configs/blue_policies/satellite_greedy_tangential_mixture_v1.yaml`

例如，下面这些卫星实验现在都会显式写：

- `blue_policy: satellite_greedy_impulse_v1`

如果你只是想保持训练模型不变、只切换蓝方启发式策略，可以直接运行：

```bash
rayexp config render experiments/eval_sensor_only_sparse_lstm_random_blue.yaml
rayexp run experiments/eval_sensor_only_sparse_lstm_random_blue.yaml
rayexp config render experiments/eval_sensor_only_sparse_lstm_tangential_blue.yaml
rayexp run experiments/eval_sensor_only_sparse_lstm_tangential_blue.yaml
rayexp config render experiments/eval_sensor_only_sparse_lstm_switch_blue.yaml
rayexp run experiments/eval_sensor_only_sparse_lstm_switch_blue.yaml
```

如果要做单策略调参，蓝方策略参数路径也是显式的：

- `blue_policy.params.action_gain`

如果要做跨策略对比，推荐直接 sweep：

- `blue_policy_ref`

如果希望看项目内自定义算法的接入方式，可以运行：

```bash
rayexp config render experiments/train_eval_custom_ppo_demo.yaml
rayexp run experiments/train_eval_custom_ppo_demo.yaml
```

这个实验组合的是：

- 环境: `configs/environments/demo_counter_env.yaml`
- 任务: `configs/tasks/demo_reward_task.yaml`
- 算法: `configs/algorithms/custom_ppo_tiny.yaml`
- 存储: `configs/storages/local_default.yaml`

其中 `custom_ppo_tiny.yaml` 的 `training.module/name` 会直接指向项目源码里的 `demo_ext.custom_ppo.DemoCustomPPO`。
当前这个自定义 PPO 实现是示例性质，目标是证明项目化 CLI 可以加载项目内训练器；它目前只覆盖单智能体、1D Box 观测、Discrete 动作的场景。

## 评估时给训练智能体观测加噪声

如果你只想在评估阶段对训练智能体看到的观测加噪，而不改训练配置，可以使用：

- 环境: `configs/environments/satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_env.yaml`
- 实验: `experiments/eval_satellite_sensor_only_sparse_gaussian_mul_noise_smoke.yaml`

这个环境配置的特点是：

- 使用 `ObservationNoiseWrapper`
- 噪声分布是 `gaussian`
- 添加方式是 `multiplicative`
- 因为当前卫星环境启用了 `use_compute_graph_proxy: true`，wrapper 会包在 trainer-facing 单智能体代理外层，因此噪声只作用在训练智能体暴露给评估器的观测上

使用方式：

1. 先跑一个与 `rllib_ppo_satellite_noise_smoke` 匹配的训练实验，得到模型路径。
2. 把 `experiments/eval_satellite_sensor_only_sparse_gaussian_mul_noise_smoke.yaml` 里的 `model_path` 改成真实模型的绝对路径。
3. 执行评估：

```bash
rayexp run experiments/eval_satellite_sensor_only_sparse_gaussian_mul_noise_smoke.yaml
```

这个示例文件里的 `model_path` 是占位写法：

```yaml
model_path: /absolute/path/to/artifacts/exported/jobs/<replace-with-train-job-id>/train_and_evaluate/checkpoints/model.zip
```

测试里验证过的链路是：

- 先运行 `train_eval_satellite_sensor_noise_smoke.yaml`
- 再把其产出的 `model_path` 回填到这个评估实验
- 最后执行评估-only 任务

## HTTP JSON 版本

等价的底层 JSON 请求样例放在：

- [http_train_eval_step_trace_demo.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/demo/http_train_eval_step_trace_demo.json)
- [http_train_eval_satellite_step_trace_demo.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/demo/http_train_eval_satellite_step_trace_demo.json)

这个 JSON 适合直接发给 HTTP 服务，或者本地调用 `run_config()` 时使用。

需要注意两点：

- `runtime_extensions.workspaces[0].path` 当前写的是 `./examples/stable_v2_demo`
  这要求命令从仓库根目录执行
- 这个 JSON 使用的是项目内自定义模块 `demo_ext.demo_env`
  所以必须保留 workspace 挂载，不能删

当前样例的结果记录有两个约定：

- artifact index 和结果中的本地文件路径，统一按项目根目录记录为相对路径
- `train_demo.yaml` 不执行评估，因此 `evaluationResultsPath` 会是 `null`

需要注意：当前 RLlib checkpoint 路径名默认叫 `model.zip`，但它可能是一个目录名，而不是单个 zip 文件。

## 远程 Ray / MinIO 样例

样例项目里额外提供了两个远程版本实验：

- `experiments/train_eval_satellite_remote_fs.yaml`
  连接 `ray://192.168.99.242:10001`，产物先落本地 artifact 目录
- `experiments/train_eval_satellite_remote_minio.yaml`
  连接 `ray://192.168.99.242:10001`，并把 artifact 上传到 MinIO

推荐使用方式：

```bash
source scripts/rayexp-activate.sh examples/stable_v2_demo
rayexp service start --host 127.0.0.1 --port 18083 --ray-address ray://192.168.99.242:10001 --json
rayexp adopt --mode service --service-base-url http://127.0.0.1:18083 --ray-address ray://192.168.99.242:10001 --python-conda-env marl_ray_310 --json
rayexp ray connect --address ray://192.168.99.242:10001 --json
rayexp ray status --json
rayexp config render experiments/train_eval_satellite_remote_fs.yaml
rayexp run experiments/train_eval_satellite_remote_fs.yaml
```

如果需要 MinIO：

```bash
export MINIO_ENDPOINT_URL=http://192.168.99.242:9000
export MINIO_BUCKET=satgame-data
export MINIO_ROOT_DIR=demo/stable_v2_remote
export MINIO_ACCESS_KEY=<access-key>
export MINIO_SECRET_KEY=<secret-key>

rayexp config render experiments/train_eval_satellite_remote_minio.yaml
rayexp run experiments/train_eval_satellite_remote_minio.yaml
```

补充说明：

- 样例项目仓库内默认配置是“远程 Ray 集群 / 本地 HTTP 地址”，不会默认连接 `242` 的 HTTP 服务
- 推荐的开发测试链路是“本地 HTTP 服务 + 远程 Ray 集群”
- 当前 CLI 最终使用哪个 Ray 后端，以项目当前的 `system.ray` 状态和实验内 `ray` 覆盖为准
- 如果希望显式切到远程 Ray，可以执行 `rayexp ray connect --address ray://192.168.99.242:10001`
- 这两个远程实验都在实验文件里显式写入了 `ray.address`
- 远程依赖通过 `experiment.ray.runtime_env.pip` 声明，避免依赖当前本地 shell 的 Python 包列表
- 如果远端镜像已经预装全部依赖，可以把 `experiment.ray.auto_required_pip` 设为 `false`，并删除或简化 `runtime_env.pip`
- 当前 242 集群如果仍然报 `Starting Ray client server failed`、`virtualenv`、`libpython3.10.so.1.0` 一类错误，说明是远端节点镜像或 Ray 集群运行时不完整，而不是 CLI 或实验配置本身的问题

如果需要一个更偏“高成功率验证”的卫星配置，当前建议先使用：

- `experiments/train_eval_sensor_only_sparse_lstm_curriculum_stage2_mid.yaml`

这个版本更适合作为本地或已修复远端镜像后的训练基线。远程 MinIO 样例的重点是验证“远程 Ray + 对象存储 artifact”链路，因此默认仍保持更小的依赖和更短的运行时长。
