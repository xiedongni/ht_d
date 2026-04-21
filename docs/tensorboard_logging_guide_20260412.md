# TensorBoard 日志配置与自定义写入指南（2026-04-12）

本文说明当前 `rayexp` / `stable_v2_demo` 项目里 TensorBoard 日志的两类来源、可配置项，以及如何在自定义代码里继续写入同一个 TensorBoard 目录。

## 1. 当前有哪两类 TensorBoard 数据

### 1.1 训练过程实时写入

由 `TrainingCoordinator` 在训练或评估过程中直接调用 `SummaryWriter` 写入。

典型来源：

- 训练迭代指标
- 训练中的评估摘要

默认会写入的常见 tag 包括：

- `train/reward_mean`
- `train/reward_min`
- `train/reward_max`
- `train/episode_length_mean`
- `train/episodes_this_iter`
- `train/num_env_steps_sampled_lifetime`
- `learner/entropy`
- `learner/entropy_coeff`
- `learner/kl`
- `learner/grad_gnorm`
- `learner/policy_loss`
- `learner/vf_loss`
- `learner/vf_explained_var`
- `learner/lr`
- `eval/mean_reward`
- `eval/mean_episode_length`
- `eval/success_rate`
- `eval/win_rate`

对应代码：

- [src/engine/training_coordinator.py](/workspace/RayRL_2/HT-EXP/src/engine/training_coordinator.py)

### 1.2 任务结束后导出

由 `logging.tensorboard_export` 控制，把任务结果、评估结果、训练历史、文本日志等再导出到 TensorBoard。

对应代码：

- [src/application/services/tensorboard_service.py](/workspace/RayRL_2/HT-EXP/src/application/services/tensorboard_service.py)

## 2. 默认新增的评估导出项

本次补充后，在 `logging.tensorboard_export.enabled: true` 且 `include_evaluation_results: true` 时，默认除了原有评估摘要文本，还会额外写入：

评估摘要标量：

- `import/eval/mean_reward`
- `import/eval/mean_episode_length`
- `import/eval/success_rate`
- `import/eval/win_rate`
- `import/eval/num_episodes`

评估扩展指标：

- `import/eval/std_reward`
- `import/eval/std_episode_length`
- `import/eval/max_reward`
- `import/eval/min_reward`
- `import/eval/success_count`
- `import/eval/win_count`

按回合展开的 episode 级序列：

- `import/eval/episode_reward`
- `import/eval/episode_length`
- `import/eval/episode_success`

同时仍会保留：

- `import/eval/summary`

它是文本摘要，不是单点折线。

## 3. 如何配置导出内容

示例：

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

字段说明：

- `enabled`
  打开结果导出
- `include_training_history`
  导出 `training_history.json` 为 `import/train/*` 标量
- `include_evaluation_results`
  导出评估摘要与评估相关数据
- `include_evaluation_metrics`
  导出 `std_reward`、`max_reward`、`success_count` 这类评估扩展指标
- `include_episode_rewards`
  导出每个回合的累计奖励到 `import/eval/episode_reward`
- `include_episode_lengths`
  导出每个回合长度到 `import/eval/episode_length`
- `include_episode_successes`
  导出每个回合成功标记到 `import/eval/episode_success`
- `include_text_logs`
  把 service / coordinator 文本日志写到 text 面板
- `max_episode_points`
  限制导出的 episode 级点数；不设或设为非正数时表示不限制

## 4. 日志目录如何确定

当前 TensorBoard 目录优先级如下：

1. `logging.tensorboard_export.event_dir`
2. 结果里的 `tensorboard_path`
3. `storage.resolved.tensorboard_dir`
4. `training.tensorboard_log`

如果 `training.tensorboard_log: true`，默认目录是：

```yaml
training:
  log_dir: ./logs
  tensorboard_log: true
```

对应：

```text
./logs/tensorboard
```

## 5. 自定义代码如何继续写到同一个 TensorBoard

推荐直接使用：

- [resolve_tensorboard_event_dir()](/workspace/RayRL_2/HT-EXP/src/application/services/tensorboard_service.py)

示例：

```python
from torch.utils.tensorboard import SummaryWriter

from src.application.services.tensorboard_service import resolve_tensorboard_event_dir


def log_custom_metrics(config_dict, episode_idx: int, episode_reward: float, fuel_left: float) -> None:
    log_dir = resolve_tensorboard_event_dir(config_dict)
    if log_dir is None:
        return

    writer = SummaryWriter(log_dir=log_dir.as_posix())
    try:
        writer.add_scalar("custom/episode_reward", float(episode_reward), int(episode_idx))
        writer.add_scalar("custom/fuel_left", float(fuel_left), int(episode_idx))
        writer.flush()
    finally:
        writer.close()
```

常见自定义写法：

- `writer.add_scalar("custom/xxx", value, step)`
- `writer.add_text("custom/debug", text, step)`
- `writer.add_histogram("custom/action_dist", values, step)`

## 6. 自定义写入时的注意事项

- 要写到同一个 `log_dir`，否则 TensorBoard 会把它当成另一份 run
- 尽量在同一个任务进程里写，避免多个进程无序往同一目录竞争
- 自定义 tag 建议统一放在 `custom/` 前缀下，和系统 tag 区分开
- 如果是高频 step 级日志，建议采样后再写，不要把 TensorBoard 当原始日志仓库

## 7. 推荐实践

如果目标是排查训练或评估行为，推荐分层写：

- 高频训练标量：继续用默认训练指标
- 评估每回合结果：用 `import/eval/episode_*`
- 项目自定义业务指标：放在 `custom/*`
- 大块 JSON / 调试文本：用 `add_text`，不要强行塞成标量

## 8. 相关文件

- [src/application/services/tensorboard_service.py](/workspace/RayRL_2/HT-EXP/src/application/services/tensorboard_service.py)
- [src/engine/training_coordinator.py](/workspace/RayRL_2/HT-EXP/src/engine/training_coordinator.py)
- [src/entry_service.py](/workspace/RayRL_2/HT-EXP/src/entry_service.py)
- [src/service/ray_job_manager.py](/workspace/RayRL_2/HT-EXP/src/service/ray_job_manager.py)
