# 运行实验

本文档说明 CLI 用户如何提交训练、评估和运行任务，以及如何查看任务状态。

当前提交统一使用：

- `run`

## 1. 提交前推荐流程

在真正提交实验前，建议先做两步：

### 1.1 校验配置

```bash
rayexp config validate experiments/train_demo.yaml
```

### 1.2 查看渲染结果

```bash
rayexp config render experiments/train_demo.yaml
rayexp config render experiments/train_demo_sweep.yaml --view summary
```

这样可以提前确认：

- 模块引用是否正确
- 覆盖项是否生效
- 仿真环境与任务是否正确组合
- 运行时资源与 artifact 策略是否符合预期

补充：

- 默认 `config render` 返回完整渲染结果
- 如果实验带 `sweep`，又只想看交叉变量，优先使用 `--view summary`

如果项目内源码、脚本资源、native library 或运行时缓存刚刚发生变化，建议在提交前先执行：

```bash
rayexp project reload-runtime --json
```

这个命令适合处理“配置没变，但持久 Ray 仍在使用旧代码 / 旧资源”的情况。

## 2. 提交实验

CLI 不再通过命令名区分训练、评估或 train-and-evaluate。
实际任务类型完全由实验配置中的 `experiment.task` 决定，例如：

- `task: train`
- `task: evaluate`
- `task: train_and_evaluate`

```bash
rayexp run experiments/train_demo.yaml
```

系统应自动完成：

- 识别项目根目录
- 渲染实验配置
- 预览并生成运行时 bundle 计划
- 提交任务
- 返回 `job_id`

如果实验配置带有 `experiment.sweep`，则 `run` 会把单个实验文件展开为多个变体，并逐个提交。
此时返回结果不再是单个 `job_id`，而是一个 batch 摘要，其中包含：

- `count`
- `items[].variant_index`
- `items[].variant_name`
- `items[].sweep_values`
- `items[].job_id`

## 3. 提交评估配置

```bash
rayexp run experiments/eval_demo.yaml
```

评估通常要求：

- 已有模型输入
- 仿真环境和任务与训练时兼容
- 当前建议通过单独的实验文件表达 `task: evaluate`

## 4. 提交运行配置

```bash
rayexp run experiments/run_demo.yaml
```

`run` 适合：

- 观察策略执行
- 查看 frame
- 做非训练型的执行验证

## 5. 提交 train-and-evaluate 配置

```bash
rayexp run experiments/train_eval_demo.yaml
```

适合：

- 训练完成后自动衔接评估
- 统一保存训练与评估产物

## 6. 查询任务

### 6.1 查看任务列表

```bash
rayexp jobs list
```

### 6.2 查看单个任务状态

```bash
rayexp jobs status <job_id>
```

### 6.3 查看日志

```bash
rayexp jobs logs <job_id>
```

### 6.4 查看结果

```bash
rayexp jobs result <job_id>
```

如果结果太大，不想直接看完整 JSON，可以用过滤视图：

```bash
rayexp jobs result <job_id> --view summary
rayexp jobs result <job_id> --view artifacts
rayexp jobs result <job_id> --view metrics
rayexp jobs result <job_id> --view configs --include-config --json
```

可用视图：

- `full`：完整结果
- `compact`：摘要、指标、路径和 artifact 索引
- `summary`：训练/评估摘要和关键路径
- `metrics`：评估指标为主
- `artifacts`：TensorBoard、模型、日志、artifact index 等路径
- `configs`：只看提交配置和解析后的运行配置

当实验开启了 step trace 时，结果里还会附带一个 `step_trace` 摘要，至少包含：

- `enabled`
- `path`
- `records`

这样即使不直接展开大 JSON，也能确认评估是否真的写出了 step 级数据。

### 6.5 查看 step trace

如果评估开启了 step trace 导出，可以直接读取 step 级 JSONL：

```bash
rayexp jobs step-trace <job_id> --json
rayexp jobs step-trace <job_id> --episode 1 --start-step 1 --end-step 10 --limit 20 --json
```

常用参数：

- `--episode`：只看某一回合
- `--start-step`：起始步，包含该步
- `--end-step`：结束步，包含该步
- `--limit`：最多返回多少条，默认 `20`

补充说明：

- 这个命令会优先从任务结果里的 artifact 元数据解析 `stepTracePath`
- 如果当前 Ray 任务管理器中已经查不到旧任务，但本地 artifact 目录仍然存在，CLI 会自动回退到本地 `artifact_index.json` 和 `evaluation_steps.jsonl`

### 6.6 启动 TensorBoard

如果训练任务开启了 `training.tensorboard_log`，或者额外启用了 `logging.tensorboard_export.enabled`，可以直接从某个任务启动 TensorBoard：

```bash
rayexp tensorboard start --job-id <job_id>
```

也可以显式指定日志目录：

```bash
rayexp tensorboard start --logdir ./artifacts/exported/jobs/<job_id>/train/logs/tensorboard
```

查看和停止：

```bash
rayexp tensorboard status
rayexp tensorboard stop
```

说明：

- 训练历史这类真正的时间序列会继续写入 TensorBoard 标量曲线。
- 单次评估结果不会再默认导出成一条“只有一个点的折线”，而是写成评估摘要文本，避免把一次性汇总值伪装成时间序列。

### 6.7 导出评估 CSV

如果只想先筛选有哪些评估记录，可先准备一份查询文件：

```json
{
  "roots": ["./artifacts/exported/jobs"],
  "filters": {
    "tasks": ["evaluate"],
    "min_win_rate": 0.1,
    "has_step_trace": true
  },
  "sort_by": "created_at",
  "sort_order": "desc",
  "limit": 20
}
```

执行方式：

```bash
rayexp data query queries/query_eval_records.json
rayexp data query queries/query_eval_records.json --json
```

说明：

- direct 模式下，这个命令直接在本地扫描 artifact
- service 模式下，这个命令会转发到 HTTP `/data/evaluations/query`
- 适合先看有哪些评估记录，再决定是否做详情查询或 CSV 导出

如果已经有评估 artifact，希望直接导出成表格，可以准备一份查询文件：

```json
{
  "roots": ["./artifacts/exported/jobs"],
  "query": {
    "from": "evaluation_records",
    "select": [
      "job_id",
      {"expr": "metrics.win_rate", "alias": "win_rate"},
      {"expr": "metrics.mean_episode_length", "alias": "mean_episode_length"}
    ],
    "order_by": [
      {"expr": "win_rate", "direction": "desc"}
    ]
  },
  "output": {
    "path": "./exports/evaluation-summary.csv"
  }
}
```

执行方式：

```bash
rayexp data export-csv queries/export_eval_summary.json
rayexp data export-csv queries/export_eval_summary.json --output /tmp/eval.csv --json
```

说明：

- direct 模式下，这个命令直接在本地读取 artifact 并写 CSV
- service 模式下，这个命令会转发到 HTTP `/data/evaluations/export/csv`
- 如果要导出 step 级数据，把 `query.from` 改成 `evaluation_steps`，并在 `select` 中读取 `info.*` 字段即可

## 7. 控制任务

当前已实现：

```bash
rayexp jobs cancel <job_id>
```

后续阶段计划补充：

- `jobs interrupt`
- `jobs resume`

## 8. 参数矩阵

参数矩阵 `sweep` 仍属于后续阶段能力，当前建议由调用方在项目外侧展开多组实验，再逐个提交。

## 9. 推荐实践

- 提交前先 `validate`
- 提交前先 `render`
- 不要直接跳过渲染排查复杂实验
- 复杂任务优先做小规模 smoke 版本再放大步数
- 如果实验依赖项目内自定义代码或资源，优先用 `config render` 检查 `runtime_extensions.workspaces` 是否已经自动补齐
