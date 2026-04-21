# CLI 命令参考

本文档列出当前 `rayexp` CLI 已实现的命令、用途和常见用法。

## 1. 全局参数

`--project-dir <path>`

- 用途：显式指定项目目录
- 适用场景：当前目录不在项目内，或者不希望依赖 `activate`

`--debug`

- 用途：打开调试模式，不再屏蔽内部标准输出和标准错误
- 适用场景：排查 Ray 初始化、依赖装配、训练提交等问题

## 2. 项目命令

`rayexp init --name <name> [--profile cli|http] [--mode direct|service] [--ray-address <addr>] [--service-base-url <url>]`

- 用途：在当前目录初始化一个新项目
- 可选：通过 `--python-conda-env <env>` 或 `--python-executable <path>` 声明项目默认 Python 环境
- `--profile cli` 是默认值，适合个人本地 CLI 使用
- `--profile cli` 默认会开启 `system.execution.direct.persistent_client=true`、`system.execution.daemon.enabled=true`、`system.execution.daemon.auto_start=true`
- `--profile cli` 也会默认生成 `system.job_store.root_dir=./artifacts/job_store` 和 `system.job_store.index.root_dir=./artifacts/job_store/index`
- `--profile http` 会默认生成一个 service-first 项目：
  `system.execution.mode=service`，`system.execution.service.base_url=http://127.0.0.1:18083`
- 示例：`rayexp init --name demo-project`
- 示例：`rayexp init --name demo-http --profile http`

`rayexp adopt --name <name> [--profile cli|http] [--mode direct|service] [--ray-address <addr>] [--service-base-url <url>]`

- 用途：将已有目录接管为项目目录
- 可选：通过 `--python-conda-env <env>` 或 `--python-executable <path>` 声明项目默认 Python 环境
- `--profile cli` 下也会写入同样的“`persistent_client + 本地持久 service 自动拉起 + job_store index`”默认项
- `--profile http` 适合把已有目录直接收敛成 HTTP 服务项目
- 示例：`rayexp adopt --name existing-project`

`rayexp status`

- 用途：查看项目概要，以及当前 Ray 后端状态摘要
- 示例：`rayexp status`

`rayexp inspect [--json]`

- 用途：查看项目布局、核心目录和系统配置位置
- 示例：`rayexp inspect --json`

`rayexp doctor [--json]`

- 用途：检查项目健康状态，并补充 Ray 配置提示
- 示例：`rayexp doctor --json`

`rayexp env status [--check] [--json]`

- 用途：输出当前项目的综合运行状态总览
- 包含：项目信息、项目健康检查、执行模式、当前 Python 与项目配置是否匹配、Ray 后端状态、配置的 HTTP service 健康状态
- 适用场景：快速确认当前 CLI 是否在正确项目、是否连上预期集群、service 地址是否可达
- `--check`：只输出有问题的部分和警告；没有问题的部分跳过
- 说明：执行过程中如果需要探测远程 Ray / service，可在 stderr 上看到即时进度提示
- 示例：`rayexp env status --json`
- 示例：`rayexp env status --check --json`

`rayexp project reload-runtime [--json]`

- 用途：清理当前项目的运行态缓存，并重新建立可用的 Ray 运行时上下文
- 默认行为：会清理 `.rayexp/runtime/`、remote workspace 本地缓存，以及项目自动生成的 `outputs/native/`
- 本地 Ray：如果当前项目使用本地常驻 Ray，会执行 `stop-local -> start-local -> warmup`
- 远程 Ray：如果当前项目使用远程 Ray，只会清理本地缓存并重新 warmup，不会直接重启远程集群
- 适用场景：项目内源码、脚本、共享库或运行时资源更新后，持久 Ray 仍然返回旧结果
- 示例：`rayexp project reload-runtime --json`

`rayexp project export-requirements [--output <path>] [--json]`

- 用途：基于项目配置的 Python 环境导出当前依赖快照并写入 requirements 文件
- 默认输出：项目根目录下的 `requirements.txt`
- 说明：如果项目配置了 `system.python.conda_env`，且当前 CLI 不在该环境中，会优先尝试通过 `conda run -n <env> python -m pip freeze` 导出
- 示例：`rayexp project export-requirements --json`

## 3. Shell 与会话命令

`rayexp self install [--shell auto|bash|zsh|fish] [--rc-file <path>] [--json]`

- 用途：把 `rayexp` 命令和补全安装到当前 shell 的 rc 文件
- 示例：`rayexp self install --json`

`rayexp self doctor [--shell auto|bash|zsh|fish] [--rc-file <path>] [--json]`

- 用途：查看 shell 接入是否已经安装
- 示例：`rayexp self doctor --json`

`rayexp self uninstall [--shell auto|bash|zsh|fish] [--rc-file <path>] [--json]`

- 用途：从 rc 文件移除 `rayexp` 接入
- 示例：`rayexp self uninstall --json`

`rayexp shell-init [--shell auto|bash|zsh|fish] [--rc-file <path>] [--install] [--print-script] [--json]`

- 用途：底层 shell 初始化命令
- 说明：通常优先使用 `self install`，只有需要查看底层 source 内容时才直接使用
- 示例：`rayexp shell-init --print-script --json`

`rayexp activate [--print-script]`

- 用途：为当前 shell 绑定项目上下文
- 示例：`rayexp activate --print-script`

`rayexp shell`

- 用途：`activate` 的别名

## 4. Ray 管理命令

## 4.1 Service 命令

`rayexp service start [--host <host>] [--port <port>] [--ray-address <addr>] [--json]`

- 用途：在当前项目内启动本地常驻 HTTP service
- 说明：旧的 `daemon` CLI 已移除，统一使用 `service` 命令；底层仍复用同一套本地持久服务机制
- 默认行为：会把 `system.execution.service.base_url` 和 `system.execution.mode=service` 写回项目配置
- 成功判定：只要本地 HTTP service 已经可达，就返回成功；Ray warmup 是否完成会继续体现在 `health.startup.ray_warmup`
- 示例：`rayexp service start --json`

`rayexp service status [--json]`

- 用途：查看当前 service 的配置、进程状态、PID、base URL 和 health
- 示例：`rayexp service status --json`

`rayexp service health [--json]`

- 用途：只看 service 的健康检查结果，重点关注 `health.reachable` 和 `health.health.data.startup.ray_warmup`
- 示例：`rayexp service health --json`

`rayexp service stop [--force] [--json]`

- 用途：停止当前项目的 service
- 示例：`rayexp service stop --json`

`rayexp service restart [--host <host>] [--port <port>] [--json]`

- 用途：重启当前项目的 service
- 示例：`rayexp service restart --json`

`rayexp service logs [--tail <n>] [--json]`

- 用途：查看当前 service 的日志
- 示例：`rayexp service logs --tail 200 --json`

`rayexp service logs-follow`

- 用途：持续跟踪 service 日志
- 示例：`rayexp service logs-follow`

`rayexp service reset-manager [--ray-address <addr>] [--json]`

- 用途：清理当前 service 背后的 detached manager actor，常用于运行时状态需要强制重建时
- 示例：`rayexp service reset-manager --json`

`rayexp ray status [--json]`

- 用途：查看当前项目的 Ray 配置、可达性、是否会回退到临时本地 Ray、本地常驻集群是否运行
- 补充：返回结果中的 `python` 字段会显示项目配置的 Python 环境与当前 CLI 实际 Python 是否一致
- 示例：`rayexp ray status --json`

`rayexp ray connect --address <ray://host:port> [--json]`

- 用途：把当前项目切换到指定远程 Ray 集群
- 示例：`rayexp ray connect --address ray://192.168.99.242:10001 --json`

`rayexp ray disconnect [--json]`

- 用途：清除当前项目中配置的 Ray 地址
- 示例：`rayexp ray disconnect --json`

`rayexp ray warmup [--json]`

- 用途：对当前项目已配置的 Ray 地址执行阻塞式预热，提前创建 / 校验任务后端
- 适用场景：希望把首次提交前的初始化耗时前移到显式准备阶段
- 示例：`rayexp ray warmup --json`

`rayexp ray start-local [--host <host>] [--port <gcs_port>] [--client-port <port>] [--dashboard-port <port>] [--no-persist] [--json]`

- 用途：启动本地常驻 Ray head 节点
- 默认行为：`--host` 默认为 `auto`，CLI 会探测当前环境可用地址，并用当前 Python 环境在后台启动常驻 Ray
- 默认行为：如果当前在项目内，会把真实可连的 `ray://...` 地址写回项目配置
- 默认行为：会异步提交一个后台 warmup 进程，避免把首次任务提交的初始化完全堆到 `run`
- 默认输出：非 `--json` 模式下只返回摘要；完整细节请使用 `--json`
- 示例：`rayexp ray start-local --json`

`rayexp ray stop-local [--force] [--keep-address] [--json]`

- 用途：停止本地常驻 Ray
- 默认行为：如果当前项目地址指向本地 Ray，会顺带清除项目地址
- 示例：`rayexp ray stop-local --force --json`

## 5. 配置命令

`rayexp config list [--json]`

- 用途：列出项目中的模块配置
- 示例：`rayexp config list --json`

`rayexp config show <config_ref> [--json]`

- 用途：查看某个配置文件
- 示例：`rayexp config show configs/algorithms/rllib_ppo.yaml --json`

`rayexp config validate <experiment_ref> [--json]`

- 用途：校验实验装配是否合法
- 默认输出为可读文本；`--json` 时返回结构化结果
- 当 `experiment.sweep` 使用旧写法时，返回结果会追加 `migration_hints`
- 示例：`rayexp config validate experiments/train_demo.yaml`
- 示例：`rayexp config validate experiments/train_demo.yaml --json`

`rayexp config render <experiment_ref> [--view full|summary]`

- 用途：渲染实验配置；默认返回完整结构，必要时可切到摘要视图
- `--view full`
  默认值，返回完整渲染结果
- `--view summary`
  适合 sweep 场景；只保留 `task`、`sweep.dimensions`、`variant_count` 与各变体的 `sweep_values`
- 示例：`rayexp config render experiments/train_demo.yaml`
- 示例：`rayexp config render experiments/train_demo_sweep.yaml --view summary`

## 6. 实验命令

`rayexp experiment list [--json]`

- 用途：列出实验定义
- 示例：`rayexp experiment list --json`

`rayexp experiment describe <experiment_ref> [--json]`

- 用途：查看实验定义
- 示例：`rayexp experiment describe experiments/train_demo.yaml --json`

`rayexp experiment clone <experiment_ref> <target_name> [--json]`

- 用途：复制一个实验定义
- 示例：`rayexp experiment clone experiments/train_demo.yaml train_demo_copy --json`

## 7. 运行命令

`rayexp run <experiment_ref> [--json]`

- 用途：提交实验任务
- 说明：CLI 不再通过命令名区分训练、评估或 train-and-evaluate；实际执行类型完全由实验配置中的 `experiment.task` 决定
- direct 模式补充：如果当前项目开启了 `system.execution.direct.persistent_client=true`，`run` / `jobs` / `artifacts` 会自动路由到本地持久 service；当服务未运行且 `system.execution.daemon.auto_start=true` 时，CLI 会先自动拉起底层服务
- 默认输出：非 `--json` 模式下只输出 `job_id`、状态和后续查询命令；`--json` 返回完整提交结构
- 示例：`rayexp run experiments/run_demo.yaml`

## 8. 计划命令

`rayexp plan validate <plan_ref> [--input <key=value>] [--json]`

- 用途：校验计划定义是否合法，并返回 step 数、错误、警告和解析后的 `inputs`
- `--input`：覆盖计划顶层 `plan.inputs` 的默认值，可重复传入
- 示例：`rayexp plan validate plans/demo.yaml --input baseline_total_timesteps=2048 --json`

`rayexp plan render <plan_ref> [--input <key=value>] [--json]`

- 用途：渲染计划定义，查看 step、bindings、outputs 和解析后的 `inputs`
- `--input`：覆盖计划顶层 `plan.inputs` 默认值，便于在真正提交前确认渲染结果
- 示例：`rayexp plan render plans/demo.yaml --input shaped_total_timesteps=1024 --json`

`rayexp plan run <plan_ref> [--input <key=value>] [--json]`

- 用途：提交计划运行
- `--input`：覆盖 `plan.inputs` 默认值，计划内部可通过 `${inputs.xxx}` 引用
- 典型场景：调试时降低训练步数、减少采样 episode，避免单独维护一份 debug plan
- 示例：`rayexp plan run plans/top_reward_shaping_pipeline_debug.yaml --input baseline_total_timesteps=2048 --input dataset_num_episodes=64 --json`

`rayexp plan list [--status <status>] [--json]`

- 用途：列出当前项目下的计划运行记录
- 示例：`rayexp plan list --status running --json`

`rayexp plan status <plan_run_id> [--json]`

- 用途：查看某次计划运行的实时状态
- 示例：`rayexp plan status <plan_run_id> --json`

`rayexp plan logs <plan_run_id> [--tail <n>] [--json]`

- 用途：查看计划 runner 日志
- 示例：`rayexp plan logs <plan_run_id> --tail 100 --json`

`rayexp plan result <plan_run_id> [--view full|summary] [--json]`

- 用途：查看计划最终结果
- `--view full`：完整返回计划状态、step 状态和输出
- `--view summary`：保留顶层输出、step 统计和关键状态，适合快速查看结果
- 示例：`rayexp plan result <plan_run_id> --view summary --json`

补充说明：

- 计划顶层现在支持 `plan.inputs`
- step `bindings` 里可以通过 `${inputs.name}` 引用输入值
- 如果没有显式传 `--input`，则使用计划 YAML 中声明的默认值

## 9. 任务命令

`rayexp jobs list [--status <status>] [--json]`

- 用途：列出任务
- 特殊行为：当项目处于“空地址直连”回退模式时，会优先返回本地记录的占位任务，状态通常为 `submitted`，并附带 `warnings`
- 示例：`rayexp jobs list --status running --json`

`rayexp jobs status <job_id> [--json]`

- 用途：查看任务状态
- 特殊行为：当任务来自进程级临时本地 Ray 回退，且原始提交进程已经结束时，会返回占位状态和原因说明，而不是直接返回空结果
- 示例：`rayexp jobs status <job_id> --json`

`rayexp jobs logs <job_id> [--tail <n>] [--json]`

- 用途：查看任务日志
- 示例：`rayexp jobs logs <job_id> --tail 200 --json`

`rayexp jobs result <job_id> [--view full|compact|summary|metrics|artifacts|configs] [--include-config] [--json]`

- 用途：查看任务结果
- 补充：可以用 `--view` 过滤大结果；`configs` 视图通常配合 `--include-config` 使用
- 示例：`rayexp jobs result <job_id> --json`

`rayexp jobs step-trace <job_id> [--episode <n>] [--start-step <n>] [--end-step <n>] [--limit <n>] [--json]`

- 用途：读取评估阶段导出的 step trace 记录
- 默认行为：先从任务结果中的 artifact 元数据解析 `stepTracePath`，再读取对应的 `evaluation_steps.jsonl`
- 回退行为：如果当前 Ray 任务管理器已经没有这个旧任务，但本地 artifact 目录仍然存在，会自动回退到本地 `artifact_index.json`
- 参数说明：
  - `--episode` 只返回指定回合
  - `--start-step` / `--end-step` 按步数闭区间过滤
  - `--limit` 控制最多返回多少条记录，默认 `20`
- 校验：如果 `--start-step > --end-step` 会直接报参数错误
- 示例：`rayexp jobs step-trace <job_id> --episode 1 --start-step 10 --end-step 30 --limit 50 --json`

`rayexp jobs cancel <job_id> [--json]`

- 用途：取消任务
- 示例：`rayexp jobs cancel <job_id> --json`

## 9. TensorBoard 命令

`rayexp tensorboard start [--job-id <job_id>] [--logdir <path-or-url>] [--host <host>] [--port <port>] [--json]`

- 用途：在后台启动 TensorBoard
- 默认行为：如果只给 `--job-id`，CLI 会先查询该任务结果里的 `tensorboardPath`
- 兼容：本地目录、相对项目路径，以及 HTTP 文件服务返回的 TensorBoard bundle URL
- 示例：`rayexp tensorboard start --job-id <job_id> --json`

`rayexp tensorboard status [--json]`

- 用途：查看当前项目下 TensorBoard 后台进程状态
- 示例：`rayexp tensorboard status --json`

`rayexp tensorboard stop [--json]`

- 用途：停止当前项目下 TensorBoard 后台进程
- 示例：`rayexp tensorboard stop --json`

## 10. 产物命令

`rayexp artifacts list <job_id> [--json]`

- 用途：查看任务产物索引
- 示例：`rayexp artifacts list <job_id> --json`

`rayexp artifacts pull <job_id> [--json]`

- 用途：拉取任务产物信息
- 示例：`rayexp artifacts pull <job_id> --json`

## 11. 数据命令

`rayexp data query <query_ref> [--json]`

- 用途：查询已有评估数据，等价于 HTTP `/data/evaluations/query`
- 输入：`query_ref` 指向一个 JSON 或 YAML 查询文件，内部通常包含 `roots`、可选 `storage`、`filters`、`sort_by`、`sort_order`、`offset`、`limit`
- 模式差异：
  - direct 模式下，CLI 在本地直接扫描 artifact
  - service 模式下，CLI 会把同一份查询请求转发到 HTTP `/data/evaluations/query`
- 当前返回的是评估记录列表或按 `job_id` 聚合后的结果；更适合“先筛选再决定后续要不要看详情 / 导出”
- 示例：`rayexp data query queries/query_eval_records.json`
- 示例：`rayexp data query examples/http_examples/data/query_evaluations_minio.json --json`

`rayexp data export-csv <query_ref> [--output <path-or-uri>] [--json]`

- 用途：对已有评估数据执行结构化查询，并将结果导出为 CSV
- 输入：`query_ref` 指向一个 JSON 或 YAML 查询文件，内部至少包含 `roots`、`query`、`output`
- 查询能力：支持 `from`、`select`、`where`、`group_by`、`having`、`order_by`、`offset`、`limit`
- 数据集：`evaluation_records` 或 `evaluation_steps`
- 输出位置：既可以是本地路径，也可以是 `s3://bucket/key`
- 模式差异：
  - direct 模式下，CLI 在本地直接扫描 artifact 并写 CSV
  - service 模式下，CLI 会把同一份查询请求转发到 HTTP `/data/evaluations/export/csv`
- `--output`：可在命令行覆盖查询文件内的 `output.path`
- 示例：`rayexp data export-csv queries/export_eval_summary.json`
- 示例：`rayexp data export-csv queries/export_eval_summary.json --output /tmp/eval.csv --json`

推荐的查询文件结构：

```json
{
  "roots": ["./artifacts/exported/jobs"],
  "query": {
    "from": "evaluation_records",
    "select": [
      "job_id",
      {"expr": "task"},
      {"expr": "metrics.win_rate", "alias": "win_rate"}
    ],
    "where": [
      {"expr": "metrics.win_rate", "op": ">=", "value": 0.1}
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

推荐的列表查询文件结构：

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
  "offset": 0,
  "limit": 20
}
```

## 12. 推荐使用顺序

推荐顺序通常是：

1. `rayexp self install`
2. `rayexp activate` 或直接进入项目目录
3. `rayexp ray status`
4. `rayexp config validate`
5. `rayexp config render`
6. `rayexp run`
7. `rayexp jobs status`
8. `rayexp jobs result`
9. `rayexp jobs step-trace`
10. `rayexp data query`
11. `rayexp data export-csv`
12. `rayexp tensorboard start`
11. `rayexp artifacts list`
