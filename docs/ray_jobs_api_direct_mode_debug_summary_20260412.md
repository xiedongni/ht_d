# Ray Jobs API / Direct Mode 改造与排障记录（2026-04-12）

本文记录 `examples/stable_v2_demo` 在 `2026-04-12` 这轮排障中的关键修改、遇到的问题、最终验证结果，以及当前可接受的使用结论。

相关项目：

- 项目目录：`/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo`
- 远端 Ray 地址：`ray://192.168.99.242:10001`
- Ray Dashboard：`http://192.168.99.242:8265`
- MinIO endpoint：`http://192.168.99.242:9000`
- 当前对象存储桶：`ht-artifacts`

另见：

- `docs/ray_client_http_service_stability_plan_20260412.md`

## 1. 背景

本轮最初的问题主要有四类：

- `rayexp run` / `rayexp jobs result` 依赖本地 HTTP service 或 Ray Client 链路，表现不稳定
- 某些任务实际已经结束或失败，但本地 `jobs result/status` 仍停留在 `submitted` 或陈旧的 `running`
- 切到 MinIO 后，任务完成后上传产物可能失败，例如 `NoSuchBucket`
- 通过 Ray Jobs API 提交后，远端 job driver 不能稳定启动，出现解释器、导入路径、嵌套 `ray client` 等问题

用户目标是：

- 尽量最小改动
- 项目级配置生效，不把 workaround 散落到单个实验配置
- 不再依赖本地 service/daemon 才能正常提交训练
- 至少把 `small_test` 这一条链路稳定跑通

## 2. 当前项目级配置

当前 `stable_v2_demo` 项目已改为：

- 执行模式：`direct`
- 远端 Ray：继续连接 `ray://192.168.99.242:10001`
- `daemon`：关闭
- `persistent_client`：关闭
- `job_store`：MinIO
- `artifact_storage`：MinIO
- `active_jobs` guard：关闭
- Ray Jobs API 远端 Python：显式指定

对应配置文件：

- [examples/stable_v2_demo/.rayexp/project.yaml](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/.rayexp/project.yaml)

其中最关键的是：

- `system.execution.mode: direct`
- `system.ray.jobs_api_py_executable: /opt/python31019/bin/python3.10`

## 3. 为什么 Ray Client 不需要远端 Python，而 Jobs API 需要

这是两种执行模型的差异，不是同一个提交流程。

### 3.1 Ray Client

`ray client` 模式下，顶层 Python driver 在本地 CLI 或本地 service 进程里。远端集群主要负责执行：

- Ray task
- Ray actor
- 这些 task/actor 继承的 runtime_env

因此本地发起连接时，不需要再额外指定“远端 job entrypoint 用哪个 Python”，因为远端并没有先独立起一个新的 job driver 进程。

### 3.2 Ray Jobs API

`Jobs API` 模式下，Ray 会在集群里单独启动一个 job entrypoint 进程。这个进程要先自己完成：

- 启动 Python
- 导入 `ray`
- 导入 `src.service.ray_jobs_entrypoint`
- 读取提交的配置
- 再在集群内启动后续训练逻辑

所以必须明确远端该用哪个 Python 解释器。否则很容易落到：

- `/usr/bin/python` 下没有 `ray`
- `conda` 不在远端 PATH
- 集群节点环境和本地假设不一致

当前做法是在项目级配置中显式指定：

- `system.ray.jobs_api_py_executable: /opt/python31019/bin/python3.10`

## 4. 本轮关键修改

### 4.1 改为 direct 模式，减少对本地 service/daemon 的依赖

当前项目提交训练时已经不再依赖本地 `service/daemon`。对这个项目来说：

- `direct` 仍然是连远端 Ray 集群
- 不是在本地起一个临时 Ray head 再训练

但仓库整体还不能直接删除 `service/daemon` 代码，因为 HTTP 模式和部分外围能力仍依赖它们。

### 4.2 新增 Jobs API 提交客户端

新增文件：

- [src/service/ray_jobs_api.py](/workspace/RayRL_2/HT-EXP/src/service/ray_jobs_api.py)

主要职责：

- 用 `JobSubmissionClient` 提交任务
- 生成远端 entrypoint 命令
- 把提交配置写到 working_dir 内的 `.rayexp/runtime/ray_jobs_api_submit/<job_id>.json`
- 为 Jobs API 补上 `src/` 的 `py_modules`
- 读取 Dashboard 返回的 live job 状态
- 从 job logs 中提取最终快照

### 4.3 新增远端 Jobs API entrypoint

新增文件：

- [src/service/ray_jobs_entrypoint.py](/workspace/RayRL_2/HT-EXP/src/service/ray_jobs_entrypoint.py)

主要职责：

- 在远端 job driver 内加载提交配置
- 把 `working_dir` workspace 重新绑到当前 `cwd`
- 把 `ray://...` 改写为集群内 `address=auto`
- 启动 `ManagedJobActor`
- 在退出前打印最终快照，供后续结果查询兜底

### 4.4 Jobs API driver 内禁用嵌套 Ray Client runtime_env 合并

修改文件：

- [src/ray_manager.py](/workspace/RayRL_2/HT-EXP/src/ray_manager.py)

新增逻辑：

- 当配置里带 `jobs_api_in_cluster: true` 时，`ray.init(address="auto")` 跳过连接期 runtime_env 合并

目的是避免：

- Jobs API job 自己已经带了 runtime_env
- driver 内再按 Ray Client 连接逻辑补一遍 runtime_env
- 最终触发 runtime_env 合并冲突

### 4.5 查询 job 状态/结果时，Jobs API 优先查 live backend

修改文件：

- [src/application/services/execution_service.py](/workspace/RayRL_2/HT-EXP/src/application/services/execution_service.py)

关键变化：

- 如果是 Ray Jobs API 后端，不再优先信本地 `job_store`
- `jobs status/result` 优先直接调用 live backend `client.get_job(job_id)`
- `logs` 仍优先可读 job_store 日志

这解决了之前常见的两类问题：

- 本地一直显示 `submitted`
- 本地显示 `HTTP 404`，但 Dashboard 上任务其实还在跑或已经完成

### 4.6 项目级 runtime guard 调整

当前项目级配置里：

- `active_jobs.enabled: false`
- `active_jobs.mode: off`

原因是之前 stale active jobs 会污染后续提交判断，导致：

- 前一个任务失败后，后续任务也被误判为资源/并发受限
- 多任务提交时 guard 噪声过大

同时保留：

- `parallelism` guard：`warn`
- `progress_watchdog`

## 5. 本轮遇到过的典型问题

### 5.1 `Unable to locate credentials`

现象：

- 训练已经跑完
- 最终状态却是 `failed`
- traceback 指向对象存储上传阶段缺少凭证

原因：

- MinIO 配置里仍依赖环境变量
- 远端执行环境没有这些环境变量

处理：

- 改为在存储配置里直接写具体值

### 5.2 `NoSuchBucket`

现象：

- 训练完成后上传 `train.log` 或其他产物失败
- 报错 `The specified bucket does not exist`

原因：

- MinIO `bucket` 不存在

结论：

- `root_dir` 不存在可以按对象 key 前缀自然创建
- 但 `bucket` 不存在不会自动创建，必须预先创建

### 5.3 Jobs API entrypoint 启不来

实际踩到过的问题包括：

- `ModuleNotFoundError: src.service`
- 远端默认落到 `/usr/bin/python`，没有 `ray`
- `conda: command not found`
- 远端 workspace 重绑后 `src` 路径仍不可导入
- driver 内继续用 `ray://...`，出现嵌套 Ray Client 问题

处理后对应修复点是：

- 补 `src/` 到 `py_modules`
- 显式指定 `jobs_api_py_executable`
- 在 entrypoint 内重绑 workspace 到 `cwd`
- 在 in-cluster driver 内把 Ray 地址改为 `auto`

### 5.4 本地状态滞后或 `404`

现象：

- `rayexp jobs result <job_id> --view summary`
- 一开始是 `running 0%`
- 很快变成 `HTTP Error 404: Not Found`
- 或一直卡在 `submitted`

根因：

- 查询链路过度依赖本地 `job_store`
- 而 Jobs API 真正权威状态在 Dashboard / Jobs backend

处理：

- Jobs API 后端查询改为优先走 live backend

### 5.5 大量 `num_env_runners` 时训练第一轮卡住

之前观察到：

- `num_env_runners=32` 时容易卡在第一轮
- 改成 `4` 后可正常推进

当前结论不是“代码必然错误”，而是：

- 现有训练配置里外层 RLlib 并行和内层环境并行会叠加
- 当 `env_runner` 很多，同时环境内部又继续用 `ray_actors`，总 actor / worker 数量会急剧放大
- 这更容易触发资源争抢、启动慢、actor 树不稳定、状态回收不及时等问题

本轮没有进一步改训练核心逻辑，只做了项目级 guard 调整和链路修复。

## 6. 验证结果

### 6.1 单元测试

执行：

```bash
conda run --no-capture-output -n marl_ray_310 python -m pytest -q \
  /workspace/RayRL_2/HT-EXP/tests/test_ray_jobs_api_client.py \
  /workspace/RayRL_2/HT-EXP/tests/test_ray_job_service_client.py \
  /workspace/RayRL_2/HT-EXP/tests/test_ray_jobs_entrypoint.py \
  /workspace/RayRL_2/HT-EXP/tests/test_ray_manager_runtime_env.py
```

结果：

- `36 passed, 4 warnings`

### 6.2 真实 small test 验证

实验配置：

- [examples/stable_v2_demo/experiments/train_default_lstm_small_test.yaml](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/experiments/train_default_lstm_small_test.yaml)

已验证成功的任务：

- `a8ea58e905e64533a38ac51a81a11c4a`
  - 最终 `succeeded`
  - `10 / 10`
  - `duration_seconds = 63.24`
- `6ad40c83951c4301a266428d87847746`
  - 最终 `succeeded`
  - `10 / 10`
  - `duration_seconds = 61.814`

并且 `rayexp jobs result <job_id> --view summary` 能返回：

- 正常的运行中进度
- 正常的最终成功状态
- MinIO 上的 artifact / log / checkpoint URL

这说明当前至少以下链路已经打通：

- 新提交任务
- 远端 Jobs API driver 启动
- 训练推进
- 结果查询
- 产物上传

## 7. 当前可以接受的结论

### 7.1 对 `stable_v2_demo` 项目

当前推荐使用方式是：

- `execution.mode = direct`
- 远端 Ray 继续通过 `system.ray.address` 连接
- 训练提交走 Ray Jobs API
- `service/daemon` 不作为这个项目训练流程的必要前置

### 7.2 对状态查询

当前 `jobs result/status` 已经比之前可靠很多，但权威来源仍然是：

- Ray Dashboard / Jobs API live 状态

本地 `job_store` 更适合作为：

- 辅助缓存
- 日志落盘
- 历史索引

而不应该成为 Jobs API 模式下唯一权威状态源。

### 7.3 对 MinIO

必须保证：

- `bucket` 预先存在
- 凭证可在提交配置中解析到

`root_dir` 只是对象 key 前缀，不需要预先创建目录。

## 8. 当前仍未完全覆盖的风险

以下问题本轮没有做重改，只是先把主链路打通：

- 大训练配置在长时间运行下是否还有 stale status 或 actor death 问题
- `num_env_runners` 很大时，RLlib 外层并行与环境内部 `ray_actors` 叠加后的资源稳定性
- 是否还需要进一步把训练配置中的“外层并行”和“内层并行”做更明确的项目级约束
- HTTP 模式下旧 service/daemon 相关命令是否还需要继续精简

## 9. 涉及的主要代码文件

- [src/service/ray_jobs_api.py](/workspace/RayRL_2/HT-EXP/src/service/ray_jobs_api.py)
- [src/service/ray_jobs_entrypoint.py](/workspace/RayRL_2/HT-EXP/src/service/ray_jobs_entrypoint.py)
- [src/application/services/execution_service.py](/workspace/RayRL_2/HT-EXP/src/application/services/execution_service.py)
- [src/ray_manager.py](/workspace/RayRL_2/HT-EXP/src/ray_manager.py)
- [examples/stable_v2_demo/.rayexp/project.yaml](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/.rayexp/project.yaml)

## 10. 相关测试文件

- [tests/test_ray_jobs_api_client.py](/workspace/RayRL_2/HT-EXP/tests/test_ray_jobs_api_client.py)
- [tests/test_ray_jobs_entrypoint.py](/workspace/RayRL_2/HT-EXP/tests/test_ray_jobs_entrypoint.py)
- [tests/test_ray_manager_runtime_env.py](/workspace/RayRL_2/HT-EXP/tests/test_ray_manager_runtime_env.py)

