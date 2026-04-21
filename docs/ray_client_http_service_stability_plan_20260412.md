# Ray Client / HTTP Service / 远端集群稳定性排查与计划（2026-04-12）

本文补充记录本轮对 `examples/stable_v2_demo` 远端 Ray 集群链路的排查结论，重点覆盖三类问题：

- 本地 `rayexp service` 与 HTTP 查询链路的稳定性
- Ray Client / specific-server 在远端集群上的不稳定表现
- 某些 job 表现为“卡住”时，如何区分是真在运行，还是远端 actor 已死但状态未收敛

## 1. 当前环境

- 项目目录：`examples/stable_v2_demo`
- 当前 service 基址：`http://127.0.0.1:18083`
- 当前远端 Ray 地址：`ray://192.168.99.242:10001`
- 当前 Dashboard / State API：`http://192.168.99.242:8265`
- 当前对象存储：MinIO，桶 `ht-artifacts`

## 2. 已确认的结论

### 2.1 本地 HTTP service 曾经存在“PID 脏状态”问题

之前 `service status/start/stop` 主要依赖 `.pid` 文件判断 HTTP service 是否存活。PID 文件失真时，会出现：

- CLI 误判服务已死
- 重复启动 `uvicorn`
- 项目配置指向的 service 与真实监听进程分裂
- 后续出现 `rayexp run` 直接 `HTTP 500`

这部分已经修复：

- 新增按 `/proc` 扫描真实 `uvicorn src.http_service:app --port <port>` 进程的逻辑
- PID 文件脏掉时可以自动回填

相关代码：

- [src/cli/app.py](/workspace/RayRL_2/HT-EXP/src/cli/app.py#L1214)
- [tests/rayexp/test_cli_app.py](/workspace/RayRL_2/HT-EXP/tests/rayexp/test_cli_app.py#L2397)

### 2.2 Ray Client 自身在当前集群上并不稳定

当前已经确认，问题不只发生在业务代码里，纯最小复现也能触发：

- 使用 `/opt/conda/envs/marl_ray_310/bin/python`
- 直接 `ray.init("ray://192.168.99.242:10001")`
- 提交一个最简单的 `@ray.remote` 函数

仍然会间歇性报：

- `ConnectionAbortedError: Initialization failure from server`
- `RuntimeError: Starting Ray client server failed`

结合之前在 head pod 上看到的现象，可以确认当前问题点在：

- Ray Client proxier
- specific server 启动链路
- runtime_env / fork / gRPC 这一层的组合

这不是当前仓库独有问题，Ray 官方文档和社区 issue 里也能看到相同方向的现象。

### 2.3 官方文档已经明确不建议把 Ray Client 当成长时 ML 任务主通路

Ray 官方文档在 `Ray Client` 页面已经直接说明：

- Ray Client 有架构限制
- 对 ML workload（例如 Tune / Train）可能“不按预期工作”
- 长时任务更推荐 `Ray Jobs`

同时官方也强调：

- Ray Client 更适合交互式 shell
- 它依赖稳定连接
- 连接丢失超过一段时间，workload 会终止

这和我们当前看到的 “specific server 偶发拉不起来 / actor 状态感知失真 / 远端 driver 残留” 是一致的。

### 2.4 runtime_env 能用，但不适合承载全部生产依赖

官方 `Environment Dependencies` 文档说明：

- `runtime_env` 可以按 job / actor / task 指定
- 它会继承、覆盖并在集群节点上安装依赖
- 也支持远端 `working_dir`

但结合我们这轮实际经验，生产部署上更稳妥的策略仍然是：

- 集群镜像预装主依赖
- `runtime_env` 只保留轻量级、确实需要动态下发的内容
- 不把 `torch`、`ray[tune]`、`tensorboard`、`boto3` 这类核心依赖完全寄托在 runtime_env 临时安装上

原因不是 `runtime_env` 不能用，而是：

- 安装慢
- 失败面多
- 和 Ray Client specific-server 叠加后更脆弱

## 3. 当前 job `795b621020f148e6b5b100d53456f632` 为什么“卡住”

### 3.1 直接现象

用户看到：

- `status: running`
- `completed_iterations: 5 / 391`
- 长时间不再增长

表面像是“训练卡在第 6 轮”。

### 3.2 已确认它不是纯配置错误

本地 job store 快照显示：

- 前 5 轮训练确实正常完成
- 第 5 轮最后更新时间为 `2026-04-12T09:59:15+00:00`
- 之后没有新的 iteration log

同时，本地缓存里存在另一条成功任务：

- `2d0c3bf8d67a4363ad9ce41f47fe6545`

它与 `795...` 的关键训练配置一致：

- `training.rllib.num_env_runners = 4`
- `training.rllib.num_envs_per_env_runner = 2`
- `training.rllib.num_gpus = 1`
- `environment.propagation_backend = ray_actors`
- `environment.propagation_workers = 4`

差异主要只是 `total_timesteps` 不同。

这说明：

- `4 env_runners + ray_actors + GPU` 这一组合不是“必现配置错误”
- `795...` 更像是一次运行期异常或状态收敛异常

### 3.3 通过 Ray Dashboard / State API 的直接证据

后续通过 `http://192.168.99.242:8265/api/v0/*` 直接查询集群状态，发现：

- `795...` 对应的远端 Ray `job_id` 是 `2f020000`
- 它对应的 `ManagedJobActor`：
  - `actor_id = 94c5a54c72f46c70264189032f020000`
  - `pid = 484388`
  - `state = DEAD`
- 它对应的 4 个 `RolloutWorker` 也全是 `DEAD`
- 它对应的一批 `_SerializedCallableActor` 也全是 `DEAD`
- 对应 `job_id=2f020000` 的 task 统计：
  - `9494` 个 task 全部 `FINISHED`
  - 没有 `RUNNING`
  - 没有 `PENDING`

因此可以确定：

- 这条 job 现在不是“仍在训练但没刷新”
- 也不是“第 6 轮真的一直在算”
- 它实际上已经失去全部训练 actor

### 3.4 为什么 UI / CLI 仍然显示 `running`

这里暴露的是当前状态同步链路的一个设计缺口。

理论上：

- `ManagedJobActor` 死掉后
- `RayJobManager.get_job()` 调 `actor.snapshot.remote()`
- 应该收到 actor 不可用异常
- 然后把 job 标成 `failed(actor_unavailable)`

代码里也确实有这条分支：

- [src/service/ray_job_manager.py](/workspace/RayRL_2/HT-EXP/src/service/ray_job_manager.py#L1154)

但当前实测现象更像是：

- `actor.snapshot.remote()` 没有稳定返回 `ActorDiedError`
- 而是经常卡成“拿不到新 snapshot”
- 管理器只能退回旧缓存 snapshot
- 旧 snapshot 停留在 `running / completed_iterations=5`

也就是说，这条 job 的“卡住”本质上是：

- 远端 `ManagedJobActor` 已死
- 但 service 侧通过 Ray Client specific-server 去感知 actor death 时发生了状态失真
- 最终对外暴露成 stale running snapshot

### 3.5 这和 Ray Client 不稳定问题是同一个方向

Dashboard 中还能看到：

- `job_id=2f020000` 对应的 driver 仍是 `RUNNING`
- 其 entrypoint 是：
  - `python3 -m ray.util.client.server ... --mode=specific-server`

这说明：

- specific-server 这个 Ray Client driver 还活着
- 但这个 driver 下面托管的训练 actor 树已经死了

所以 `795...` 的问题并不是单纯训练代码逻辑卡死，而是：

- Ray Client specific-server 仍活着
- 其托管 job actor 树已死
- 状态同步没有及时把 job 收敛到 terminal state

## 4. 当前更靠谱的排查方式

在当前集群上，排查 job 是否真的还在运行，优先级建议如下：

1. `rayexp jobs logs`
2. `rayexp jobs result --view summary`
3. Dashboard State API
4. 最后才依赖 Ray Client 交互式调试

原因是：

- `rayexp jobs result` 只能看到 job store 里的快照
- 快照可能是 stale 的
- Dashboard State API 能直接看到 actor / task 是否还活着

当前这类问题最关键的判断规则：

- 如果 `ManagedJobActor` / `RolloutWorker` / `_SerializedCallableActor` 已全死
- 且对应 job 的 task 没有 `RUNNING`
- 那么业务上就应视为“任务已失效”，即使 `jobs result` 还显示 `running`

## 5. 短期建议

### 5.1 保留当前 HTTP service 提交链路，但把 Ray Client 当成不稳定底座对待

短期内可以继续使用：

- `rayexp service`
- `rayexp run`
- `rayexp jobs result`

但需要接受一个现实：

- 当前底层仍然依赖 Ray Client specific-server
- 所以它不是完全可靠的长时任务控制面

### 5.2 生产环境尽量预装依赖

建议重建镜像并预装：

- `torch`
- `tensorboard`
- `boto3`
- `fsspec`
- `ray[tune]` / RLlib 相关依赖
- 样例项目自身依赖

运行时只用 runtime_env 下发：

- 小量工作目录
- 少量环境变量
- 必要的小依赖增量

### 5.3 继续保留 `runtime_env`，但不要把它当主安装器

保留原因：

- 用户仍然需要自定义环境和第三方库

但要控制使用方式：

- cluster_preinstalled 为主
- runtime_env 为补充
- 避免在每次 service / job 启动时做大体量安装

### 5.4 诊断 job 是否真卡住时，优先查 State API

推荐保留一套固定检查动作：

- 查 `/api/v0/actors`
- 查 `/api/v0/tasks`
- 看 `ManagedJobActor` 是否还活着
- 看 `RolloutWorker` 是否还活着
- 看对应 job 有没有 `RUNNING` task

## 6. 中期改造建议

### 6.1 给 job 状态同步增加“actor death 对账”兜底

当前最值得补的是：

- 当 `actor.snapshot.remote()` 连续超时
- 且快照长期不更新
- 再额外通过 State API 或 Ray State CLI 对账

一旦发现：

- `ManagedJobActor` 已 `DEAD`
- 或该 job 下 actor 树已全部 `DEAD`
- 或该 job 下已无运行中 task

就应把 job 明确收敛为：

- `failed`
- 错误类型可标记为 `actor_unavailable` / `stale_running_snapshot`

### 6.2 为 service 增加显式“清理脏 manager / specific-server”能力

当前已有 reset manager 相关基础，但还不够系统。

建议补齐：

- 显式清除旧 `rayrl_job_manager`
- 清理本地 service PID / runtime 状态
- 必要时清理过期 specific-server driver 对应的 manager 记录

### 6.3 长期上减少对 Ray Client 的依赖

结合官方建议，长期更稳的方向是：

- 让长时训练任务更接近 Jobs API 模式
- 把 service 作为轻量 HTTP 门面
- 真正的长时任务提交和状态管理，尽量走更“作业化”的机制

这样能减少：

- 交互式连接稳定性问题
- specific-server 生命周期问题
- driver 存活但 actor 树已死的灰色状态

## 7. 参考资料

官方文档：

- Ray Client: https://docs.ray.io/en/latest/cluster/running-applications/job-submission/ray-client.html
- Ray Jobs Overview: https://docs.ray.io/en/latest/cluster/running-applications/job-submission/index.html
- Environment Dependencies / runtime_env: https://docs.ray.io/en/latest/ray-core/handling-dependencies.html

社区 / issue：

- Ray Client with runtime_env container fails specific server startup:
  https://github.com/ray-project/ray/issues/29852
- runtime_env passed to `ray.init` can trigger Ray Client specific server startup failure:
  https://discuss.ray.io/t/cant-connect-to-ray-cluster-when-passing-runtime-env-to-ray-init/14414
- Many simultaneous client-server connections can fail:
  https://discuss.ray.io/t/error-when-creating-many-simultaneous-client-server-connections/8491

仓库内相关文件：

- [docs/rayexp_remote_http_cli_debug_summary_20260410.md](/workspace/RayRL_2/HT-EXP/docs/rayexp_remote_http_cli_debug_summary_20260410.md)
- [src/cli/app.py](/workspace/RayRL_2/HT-EXP/src/cli/app.py)
- [src/ray_manager.py](/workspace/RayRL_2/HT-EXP/src/ray_manager.py#L86)
- [src/service/ray_job_manager.py](/workspace/RayRL_2/HT-EXP/src/service/ray_job_manager.py#L1154)

