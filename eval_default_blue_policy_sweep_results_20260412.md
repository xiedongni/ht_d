# 评估配置
```yaml
name: eval_default_blue_policy_sweep

experiment:
  task: evaluate
  environment: default_satellite_env
  task_definition: satellite_capture_eval_task
  algorithm: rllib_ppo_sensor_only_sparse_lstm
  storage: minio_remote_242
  blue_policy: satellite_greedy_impulse_v1
  model_path: http://192.168.99.242:9000/ht-artifacts/demo/stable_v2_remote/jobs/sync-train_and_evaluate-85178fe6d834/train_and_evaluate/checkpoints/model.zip?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=htminioadmin%2F20260412%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20260412T134140Z&X-Amz-Expires=604800&X-Amz-SignedHeaders=host&X-Amz-Signature=0206f6ad71e45746be4f4b68bb5bd492ebdbc02cc339e7eb099a410f74d4b817
  evaluation:
    num_episodes: 20
    output_dir: ./outputs/evaluation_default_blue_policy_sweep
    step_trace:
      enabled: true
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
  parallelism:
    experiment_parallelism: 1
    evaluation_parallelism:
      mode: threads
      num_workers: 4
  sweep:
    blue_policy_ref:
      kind: values
      values:
        - satellite_greedy_impulse_v1
        - satellite_distance_switch_v1
        - satellite_greedy_tangential_mixture_v1
        - satellite_random_impulse_v1
        - satellite_tangential_escape_v1
        - satellite_velocity_aware_escape_v1
```

训练使用的蓝方策略为 satellite_greedy_impulse_v1

训练配置：
```yaml
name: train_default_lstm

experiment:
  task: train_and_evaluate
  environment: default_satellite_env
  task_definition: satellite_capture_eval_task
  algorithm: rllib_ppo_sensor_only_sparse_lstm
  storage: minio_remote_242
  blue_policy: satellite_greedy_impulse_v1
  ray:
    address: ray://192.168.99.242:10001
    dependency_strategy: cluster_preinstalled
    include_default_service_pip: false
    auto_required_pip: false
  training:
    total_timesteps: 50_000
    n_steps: 32
    batch_size: 512
    n_epochs: 6
    n_eval_episodes: 24
    seed: 20260411
    evaluation_seed: 20261408
    best_checkpoint_metric: win_rate
    best_checkpoint_eval_interval: 10
    best_checkpoint_num_episodes: 24
    restore_best_checkpoint_after_training: true
    tensorboard_log: true
    rllib:
      num_env_runners: 4
      num_envs_per_env_runner: 2
      num_cpus_per_env_runner: 1

      num_gpus: 1
      num_gpus_per_env_runner: 0

      train_batch_size: 1024
      minibatch_size: 256
      rollout_fragment_length: auto
      model:
        fcnet_hiddens: [128, 128]
        fcnet_activation: tanh
        use_lstm: true
        lstm_cell_size: 128
        max_seq_len: 24
        lstm_use_prev_action: true
        lstm_use_prev_reward: true
  evaluation:
    num_episodes: 64
  logging:
    tensorboard_export:
      enabled: true
      include_training_history: true
      include_evaluation_results: true
      include_text_logs: true
  parallelism:
    evaluation_parallelism:
      mode: threads
      num_workers: 4
```

# `eval_default_blue_policy_sweep` 结果整理

日期: 2026-04-12

实验配置:
- [`examples/stable_v2_demo/experiments/eval_default_blue_policy_sweep.yaml`](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/experiments/eval_default_blue_policy_sweep.yaml)

相关代码修复:
- `sensor_only` 蓝方策略支持: [`examples/stable_v2_demo/src/demo_ext/blue_policies.py`](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/src/demo_ext/blue_policies.py)
- remote workspace cache 失效修复: [`src/runtime_extensions.py`](/workspace/RayRL_2/HT-EXP/src/runtime_extensions.py)

说明:
- 下方列的是稳定的远程对象路径，不包含临时 presigned query 参数。
- 如需直接下载，可重新执行 `rayexp jobs result <job_id> --json` 获取最新签名 URL。

## 评估结果

| Blue Policy | Job ID | Success Rate | Win Rate | Mean Reward | Mean Episode Length | Blue Nonzero DV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `satellite_greedy_impulse_v1` | `008799389e61464888f478d3e2eb7bd0` | `0.4` | `0.4` | `0.4` | `18.2` | `232 / 364` |
| `satellite_distance_switch_v1` | `894823bee35b44b3a95bcf7acacf33cf` | `0.6` | `0.6` | `0.6` | `14.4` | `200 / 288` |
| `satellite_greedy_tangential_mixture_v1` | `1809105080454abd9ccc35faff3e4c46` | `0.4` | `0.4` | `0.4` | `17.8` | `356 / 356` |
| `satellite_random_impulse_v1` | `596e4253fbc848809f25385427c1c98b` | `0.4` | `0.4` | `0.4` | `17.65` | `233 / 353` |
| `satellite_tangential_escape_v1` | `b4632a9885ff49c381068c9a9ffaed69` | `0.6` | `0.6` | `0.6` | `14.4` | `200 / 288` |
| `satellite_velocity_aware_escape_v1` | `8ecc07cf68c141ed83e99afad2f396db` | `0.4` | `0.4` | `0.4` | `17.8` | `224 / 356` |

## 远程产物路径

### `satellite_greedy_impulse_v1`

- Job ID: `008799389e61464888f478d3e2eb7bd0`
- Result: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-67b9eb19cd28/evaluate/evaluation/evaluation_results.json`
- Step Trace: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-67b9eb19cd28/evaluate/evaluation/evaluation_steps.jsonl`
- TensorBoard: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-67b9eb19cd28/evaluate/logs/tensorboard.bundle.zip`
- Artifact Index: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-67b9eb19cd28/evaluate/artifact_index.json`

### `satellite_distance_switch_v1`

- Job ID: `894823bee35b44b3a95bcf7acacf33cf`
- Result: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-0eda364d9036/evaluate/evaluation/evaluation_results.json`
- Step Trace: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-0eda364d9036/evaluate/evaluation/evaluation_steps.jsonl`
- TensorBoard: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-0eda364d9036/evaluate/logs/tensorboard.bundle.zip`
- Artifact Index: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-0eda364d9036/evaluate/artifact_index.json`

### `satellite_greedy_tangential_mixture_v1`

- Job ID: `1809105080454abd9ccc35faff3e4c46`
- Result: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-83c58c4102d7/evaluate/evaluation/evaluation_results.json`
- Step Trace: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-83c58c4102d7/evaluate/evaluation/evaluation_steps.jsonl`
- TensorBoard: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-83c58c4102d7/evaluate/logs/tensorboard.bundle.zip`
- Artifact Index: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-83c58c4102d7/evaluate/artifact_index.json`

### `satellite_random_impulse_v1`

- Job ID: `596e4253fbc848809f25385427c1c98b`
- Result: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e7a3757e9a94/evaluate/evaluation/evaluation_results.json`
- Step Trace: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e7a3757e9a94/evaluate/evaluation/evaluation_steps.jsonl`
- TensorBoard: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e7a3757e9a94/evaluate/logs/tensorboard.bundle.zip`
- Artifact Index: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e7a3757e9a94/evaluate/artifact_index.json`

### `satellite_tangential_escape_v1`

- Job ID: `b4632a9885ff49c381068c9a9ffaed69`
- Result: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-305f83fa4d84/evaluate/evaluation/evaluation_results.json`
- Step Trace: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-305f83fa4d84/evaluate/evaluation/evaluation_steps.jsonl`
- TensorBoard: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-305f83fa4d84/evaluate/logs/tensorboard.bundle.zip`
- Artifact Index: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-305f83fa4d84/evaluate/artifact_index.json`

### `satellite_velocity_aware_escape_v1`

- Job ID: `8ecc07cf68c141ed83e99afad2f396db`
- Result: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e0de87f7783e/evaluate/evaluation/evaluation_results.json`
- Step Trace: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e0de87f7783e/evaluate/evaluation/evaluation_steps.jsonl`
- TensorBoard: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e0de87f7783e/evaluate/logs/tensorboard.bundle.zip`
- Artifact Index: `ht-artifacts/demo/stable_v2_remote/jobs/sync-evaluate-e0de87f7783e/evaluate/artifact_index.json`

## 简要结论

- 本轮结果里，`satellite_distance_switch_v1` 和 `satellite_tangential_escape_v1` 表现最好，`success_rate=0.6`。
- `satellite_greedy_tangential_mixture_v1` 全程都有蓝方非零推力，但在当前配置下收益没有超过 `distance_switch` / `tangential_escape`。
