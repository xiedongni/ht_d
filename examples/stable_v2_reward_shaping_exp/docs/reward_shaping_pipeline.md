# 奖励塑形训练流程说明

本文档整理 `examples/stable_v2_reward_shaping_exp` 当前已经验证跑通的卫星环境奖励塑形流程，包括：

- 基线训练与评估
- 离线轨迹收集
- 奖励塑形器离线训练
- 基于塑形奖励的重新训练与评估
- 二轮 bootstrap 尝试
- 关键配置文件应该怎么写
- 当前结果与结论

本文档只覆盖卫星环境：

- 环境入口: [src/envs/ob_gym_multi_satellite.py](/workspace/HT-EXP/src/envs/ob_gym_multi_satellite.py)
- 项目环境模块: [satellite_1v1_sensor_only_sparse_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/satellite_1v1_sensor_only_sparse_env.yaml)
- 仿真参数: [satellite_1v1_sensor_only_sparse_simulation.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/simulations/satellite_1v1_sensor_only_sparse_simulation.yaml)

## 1. 总体流程

当前跑通的完整链路是：

1. 用基线 PPO 模型在稀疏卫星环境上训练并固定评估。
2. 用训练好的策略回放收集离线轨迹，输出为 `trajectory_dataset` bundle。
3. 用离线轨迹训练奖励塑形器，输出为 `reward_shaping_artifact` bundle。
4. 在环境里挂载 `reward_shaping`，保持其余训练条件尽量不变，重新训练 PPO 并评估。
5. 如果做二轮尝试，则拿第一轮塑形后的模型重新收集 2000 条轨迹，再重复步骤 3 和 4。

数据流向如下：

```text
baseline checkpoint
  -> offline trajectory dataset bundle
  -> reward shaping artifact bundle
  -> shaped training checkpoint
  -> optional round-2 dataset bundle
  -> round-2 artifact bundle
  -> round-2 shaped checkpoint
```

## 2. 基线训练配置

基线实验入口使用：

- [train_eval_sensor_only_sparse_lstm.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/experiments/train_eval_sensor_only_sparse_lstm.yaml)

这个实验引用了：

- 环境: [satellite_1v1_sensor_only_sparse_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/satellite_1v1_sensor_only_sparse_env.yaml)
- 仿真: [satellite_1v1_sensor_only_sparse_simulation.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/simulations/satellite_1v1_sensor_only_sparse_simulation.yaml)
- 算法: [rllib_ppo_sensor_only_sparse_lstm.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/algorithms/rllib_ppo_sensor_only_sparse_lstm.yaml)
- 任务: [satellite_capture_eval_task.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/tasks/satellite_capture_eval_task.yaml)

基线实验的核心特点：

- 训练任务是 `train_and_evaluate`
- 远程 Ray 地址是 `ray://192.168.99.242:10001`
- 训练总步数在实验里覆盖到 `393216`
- 评估固定为 `64` 个 episode
- 最优 checkpoint 选择指标为 `win_rate`

## 3. 轨迹收集配置怎么写

离线数据收集不是单独的环境类型，而是在原环境上增加两部分：

1. 环境里打开 `trajectory_collection`
2. 算法改成 `PolicyTrajectoryCollectorAlgorithm`

可参考：

- 收集环境示例: [satellite_1v1_sensor_only_sparse_collect_dataset_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/satellite_1v1_sensor_only_sparse_collect_dataset_env.yaml)
- 实际 2000 条收集配置: [benchmark_20260419T095638Z_collect2000_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/benchmark_20260419T095638Z_collect2000_env.yaml)
- 收集算法实现: [job_algorithms.py](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/src/demo_ext/reward_shaping/job_algorithms.py)

环境配置最小写法：

```yaml
environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
  training_agent_key: red_0
  multi_agent_env: true
  use_compute_graph_proxy: true
  adapter:
    module: demo_ext.reward_shaping.adapter
    name: ProjectSingleAgentAdapter
  trajectory_collection:
    enabled: true
    kind: directory_npz
    output_dir: outputs/reward_shaping/benchmark_runs/<run_id>/dataset
    overwrite: true
    state_adapter:
      kind: satellite_sensor_only

simulation_ref: satellite_1v1_sensor_only_sparse_simulation
```

收集算法配置最小写法：

```yaml
training:
  module: demo_ext.reward_shaping.job_algorithms
  name: PolicyTrajectoryCollectorAlgorithm
  dataset_dir: outputs/reward_shaping/benchmark_runs/<run_id>/dataset
  model_path: <baseline_or_shaped_checkpoint_url>
  num_episodes: 2000
  deterministic: true
  evaluation_seed: 20261408
  policy:
    module: src.impl.rllib_rl
    name: RLlibRL
    algorithm: PPO
    framework: torch
    ...
```

这里要注意：

- `model_path` 是“拿哪个已训练模型去 rollout 收集数据”。
- 第一轮 `2000` 条数据使用的是 baseline checkpoint，不是塑形后的 checkpoint。
- 第二轮 `2000` 条数据才使用第一轮塑形模型 checkpoint。
- `adapter` 和 `state_adapter` 负责把真实环境观测压成离线塑形器需要的单智能体状态表示。

## 4. 奖励塑形器训练配置怎么写

奖励塑形器训练使用 `RewardShapingArtifactTrainerAlgorithm`。

可参考：

- 算法实现: [job_algorithms.py](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/src/demo_ext/reward_shaping/job_algorithms.py)
- 第一轮 artifact 配置: [benchmark_20260419T095638Z_artifact2000_alg.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/algorithms/benchmark_20260419T095638Z_artifact2000_alg.yaml)
- 第二轮 artifact 配置: [benchmark_20260419T133100Z_round2_artifact2000_alg.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/algorithms/benchmark_20260419T133100Z_round2_artifact2000_alg.yaml)

最小配置结构：

```yaml
training:
  module: demo_ext.reward_shaping.job_algorithms
  name: RewardShapingArtifactTrainerAlgorithm
  dataset_path: <trajectory_dataset_bundle_url>
  artifact_output_dir: outputs/reward_shaping/benchmark_runs/<run_id>/artifact
  trainer:
    algorithm: top
    device: cpu
    representation_epochs: 20
    subgoal_epochs: 20
    batch_size: 512
    latent_dim: 64
    representation_hidden_dims: [128, 128]
    subgoal_hidden_dims: [128, 128]
    task_type: goal_conditioned
    goal_subgoal_n: -1
    train_ratio: 0.8
    seed: 20260419
```

当前仓库里已经跑通的是 `TOP` 这一路。

## 5. 塑形训练配置怎么写

塑形训练本质上还是原 PPO 训练，只是在环境里加 `reward_shaping`。

可参考：

- 通用塑形环境模板: [satellite_1v1_sensor_only_sparse_top_shaping_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/satellite_1v1_sensor_only_sparse_top_shaping_env.yaml)
- 第一轮实际环境: [benchmark_20260419T095638Z_shaping2000_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/benchmark_20260419T095638Z_shaping2000_env.yaml)
- 第二轮实际环境: [benchmark_20260419T133100Z_round2_shaping2000_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/benchmark_20260419T133100Z_round2_shaping2000_env.yaml)

核心写法：

```yaml
environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
  training_agent_key: red_0
  multi_agent_env: true
  use_compute_graph_proxy: true
  adapter:
    module: demo_ext.reward_shaping.adapter
    name: ProjectSingleAgentAdapter
  reward_shaping:
    enabled: true
    algorithm: top
    artifact_path: <reward_shaping_artifact_bundle_url>
    gamma: 0.995
    beta: 0.2
    beta_start: 0.0
    beta_warmup_steps: 4096
    phi_cap: 0.001
    subgoal_update_interval: 8
    use_tanh: true
    device: cpu
    state_adapter:
      kind: satellite_sensor_only

simulation_ref: satellite_1v1_sensor_only_sparse_simulation
```

这里要注意：

- `artifact_path` 不是本地目录，而是训练出来的 artifact bundle 路径，可以是 HTTP URL。
- 塑形训练时，原 PPO 的训练参数尽量和 baseline 保持一致，这样更容易看清塑形本身带来的增益。
- `gamma` 最好和在线训练算法的 `gamma` 对齐，当前实验使用 `0.995`。

## 6. 一轮完整命令流程

推荐先激活项目环境：

```bash
source scripts/rayexp-activate.sh examples/stable_v2_reward_shaping_exp
```

考虑到某些 `zsh` 补全环境里会出现 `mapfile` 兼容问题，最稳妥的方式是直接用 Python 入口：

```bash
source ~/.zshrc
conda activate marl_ray_310
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp run <experiment.yaml> --json
```

最常用的查询命令：

```bash
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp jobs status <job_id> --json
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp jobs result <job_id> --view full --json
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp jobs logs <job_id> --json
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp jobs list --json
```

如果只是想一键自动生成一套基线 -> 收集 -> artifact -> 塑形的配置并提交，可以参考脚本：

- [run_reward_shaping_benchmark.py](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/scripts/run_reward_shaping_benchmark.py)

这个脚本会：

- 从基线实验克隆出一套运行时配置
- 自动生成收集环境、artifact 配置和塑形环境
- 依次提交并轮询 job 状态
- 最后输出报告

如果希望把这条链路交给 `rayexp` 原生编排，也可以直接执行计划：

```bash
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp plan run plans/top_reward_shaping_pipeline.yaml --json
```

现在这个计划已经支持顶层 `plan.inputs`，所以不需要再单独维护一份“临时改步数”的 YAML 才能调试。可以直接在命令行覆盖关键参数：

```bash
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp \
  plan run plans/top_reward_shaping_pipeline_debug.yaml \
  --input baseline_total_timesteps=2048 \
  --input shaped_total_timesteps=1024 \
  --input dataset_num_episodes=64 \
  --json
```

如果只是想确认覆盖后的计划是否正确渲染，也可以先执行：

```bash
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp \
  plan render plans/top_reward_shaping_pipeline_debug.yaml \
  --input baseline_total_timesteps=2048 \
  --input shaped_total_timesteps=1024 \
  --json
```

对应查询命令：

```bash
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp plan status <plan_run_id> --json
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp plan logs <plan_run_id> --json
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp plan result <plan_run_id> --json
python -m src.cli.app --project-dir examples/stable_v2_reward_shaping_exp plan result <plan_run_id> --view summary --json
```

计划样例：

- [top_reward_shaping_pipeline.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/plans/top_reward_shaping_pipeline.yaml)
- [top_reward_shaping_pipeline_debug.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/plans/top_reward_shaping_pipeline_debug.yaml)

这个计划默认引用的是专门给 plan 准备的远程实验配置：

- [train_eval_sensor_only_sparse_lstm_plan.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/experiments/train_eval_sensor_only_sparse_lstm_plan.yaml)
- [collect_sensor_only_sparse_top_dataset_plan.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/experiments/collect_sensor_only_sparse_top_dataset_plan.yaml)
- [train_reward_shaping_artifact_top_plan.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/experiments/train_reward_shaping_artifact_top_plan.yaml)
- [train_eval_sensor_only_sparse_lstm_top_shaping_plan.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/experiments/train_eval_sensor_only_sparse_lstm_top_shaping_plan.yaml)

这个计划做了四件事：

- 基线训练并提取 `result.checkpoint_path`
- 把这个 checkpoint 绑定到采样任务的 `training.model_path`
- 把采样得到的 bundle 绑定到 artifact 训练任务的 `training.dataset_path`
- 把 artifact bundle 绑定到塑形环境里的 `environment.reward_shaping.artifact_path`

两个计划现在都声明了这些常用输入：

- `baseline_total_timesteps`
- `baseline_eval_episodes`
- `baseline_result_episodes`
- `dataset_num_episodes`
- `shaped_total_timesteps`
- `shaped_eval_episodes`
- `shaped_result_episodes`

其中：

- 正式版 [top_reward_shaping_pipeline.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/plans/top_reward_shaping_pipeline.yaml) 保留完整训练默认值
- 调试版 [top_reward_shaping_pipeline_debug.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/plans/top_reward_shaping_pipeline_debug.yaml) 使用较小默认值，方便快速排查链路问题

这里有一个关键约束：

- 如果 step 产物只写到 `local_default`，得到的通常是 `./artifacts/exported/...` 这种项目内相对路径。
- 在远程 Ray Jobs 模式下，不同 step 运行在不同 runtime package 里，这种本地相对路径不会自动跨 job 共享。
- 所以 reward-shaping 这种多 step plan 必须使用共享存储，这里默认切到 `minio_remote_242`。
- `--view summary` 适合快速看最终状态，它会保留计划级状态、step 统计和顶层输出，避免被完整 job 结果淹没。

当前 `plan_ref` 和 step 里的 `experiment_ref` 都支持本地路径、HTTP URL 和 `s3://` 形式的远程配置引用。

## 7. 实际跑通结果

### 7.1 基线评估

修正评估指标后的基线结果：

- job_id: `0cabbed86be64e67820119fb574faa0c`
- mean_reward: `0.203125`
- mean_episode_length: `21.5625`
- success_rate: `0.203125`
- win_rate: `0.203125`
- num_episodes: `64`

对应报告：

- [20260419T095638Z_collect2000_report.json](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/benchmark_runs/20260419T095638Z_collect2000_report.json)

### 7.2 第一轮塑形

第一轮实际流程：

1. 用 baseline checkpoint 收集 2000 条轨迹
2. 用这 2000 条轨迹训练第一轮 `TOP` artifact
3. 挂载第一轮 artifact 重新训练并评估

第一轮关键 job：

- collection: `908170009d734e48a6c799db3316303e`
- artifact: `43ef51512b384145bedb48951ae9e372`
- shaping train_and_evaluate: `9c014abddc3b4e79b4599b7f4d396549`

第一轮离线数据：

- num_episodes: `2000`
- num_steps: `44602`
- success_episodes: `268`
- success_ratio: `0.134`

第一轮塑形评估：

- mean_reward: `0.40661855275444647`
- mean_episode_length: `17.75`
- success_rate: `0.40625`
- win_rate: `0.40625`
- num_episodes: `64`

对应报告：

- [20260419T095638Z_collect2000_report.md](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/benchmark_runs/20260419T095638Z_collect2000_report.md)

这里必须强调：

- 第一轮 `success_ratio=0.134` 说的是“第一轮离线数据收集时，baseline 模型 rollout 出来的成功轨迹占比”。
- 它不是第一轮塑形后最终模型的评估胜率。
- 第一轮塑形后最终模型的固定评估结果是 `win_rate=0.40625`。

### 7.3 第二轮 bootstrap

第二轮实际流程：

1. 用第一轮塑形模型 checkpoint 再收集 2000 条轨迹
2. 用这 2000 条轨迹训练第二轮 artifact
3. 挂载第二轮 artifact 再训练并评估

第二轮关键 job：

- collection: `6e1bb6eb715a491d9db07eb78f45ac16`
- artifact: `bf8b19f7b6804f219e6a0cc2bcf76123`
- shaping train_and_evaluate: `9706b160bca44581b2a2304f4a040c31`

第二轮离线数据：

- num_episodes: `2000`
- num_steps: `36214`
- success_episodes: `796`
- success_ratio: `0.398`

第二轮塑形评估：

- mean_reward: `0.40636749574999786`
- mean_episode_length: `17.75`
- success_rate: `0.40625`
- win_rate: `0.40625`
- num_episodes: `64`

对应报告：

- [20260419T133100Z_round2_report.json](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/benchmark_runs/20260419T133100Z_round2_report.json)
- [20260419T133100Z_round2_report.md](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/benchmark_runs/20260419T133100Z_round2_report.md)

## 8. 结果分析

当前最重要的观察有三点。

第一，第一轮塑形是有效的。

- 基线 `win_rate` 从 `0.203125` 提升到 `0.40625`
- `mean_episode_length` 从 `21.5625` 降到 `17.75`
- 说明塑形奖励帮助策略更快、更稳定地完成捕获

第二，第二轮 bootstrap 明显提升了离线数据质量，但没有继续提升最终策略评估。

- 第一轮收集数据成功占比: `13.4%`
- 第二轮收集数据成功占比: `39.8%`
- 但第二轮最终评估仍然停在 `win_rate=0.40625`

这说明：

- “用更强策略去收集更高质量的离线数据”这一步本身是成立的
- 当前瓶颈更可能在 `TOP` artifact 的表达能力、训练目标、或在线塑形超参上
- 而不是链路跑不通，也不是第二轮收集没有拿到更好的数据

第三，早期出现的 `win_rate=0` 结果不能再参考。

之前 serial evaluate 有一个指标采集问题，导致环境里的成功信息没有传到最终聚合结果里。这个问题已经修复在：

- [training_coordinator.py](/workspace/HT-EXP/src/engine/training_coordinator.py)

因此现在文档里引用的 `0.203125` 和 `0.40625` 才是可信结果。

## 9. 当前建议

如果继续做下一轮实验，不建议直接机械地做第三轮 bootstrap，更建议先调以下两部分。

1. 调 artifact 训练超参。

- `representation_epochs`
- `subgoal_epochs`
- `latent_dim`
- `task_type`
- `goal_subgoal_n`

2. 调在线塑形注入强度。

- `beta`
- `phi_cap`
- `subgoal_update_interval`
- `beta_warmup_steps`

当前现象很像：

- 数据质量已经上去了
- 但塑形函数对在线策略优化的边际收益已经接近平台期

## 10. 相关文件索引

最重要的入口文件如下。

基础配置：

- [train_eval_sensor_only_sparse_lstm.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/experiments/train_eval_sensor_only_sparse_lstm.yaml)
- [satellite_1v1_sensor_only_sparse_env.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/environments/satellite_1v1_sensor_only_sparse_env.yaml)
- [satellite_1v1_sensor_only_sparse_simulation.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/simulations/satellite_1v1_sensor_only_sparse_simulation.yaml)
- [rllib_ppo_sensor_only_sparse_lstm.yaml](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/configs/algorithms/rllib_ppo_sensor_only_sparse_lstm.yaml)

塑形相关实现：

- [job_algorithms.py](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/src/demo_ext/reward_shaping/job_algorithms.py)
- [collector.py](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/src/demo_ext/reward_shaping/collector.py)
- [dataset.py](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/src/demo_ext/reward_shaping/dataset.py)
- [bundle.py](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/src/demo_ext/reward_shaping/bundle.py)

实际报告：

- [20260419T095638Z_collect2000_report.json](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/benchmark_runs/20260419T095638Z_collect2000_report.json)
- [20260419T133100Z_round2_report.json](/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp/outputs/reward_shaping/benchmark_runs/20260419T133100Z_round2_report.json)
