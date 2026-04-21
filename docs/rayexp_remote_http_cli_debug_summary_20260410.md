# Rayexp 远程集群 / HTTP / CLI 联调总结（2026-04-10）

本文记录 `2026-04-10` 这轮排障中实际踩到的问题、根因、修复动作和后续操作建议。

目标背景：

- 项目：`examples/stable_v2_demo`
- 远端 Ray 地址：`ray://192.168.99.242:10001`
- 使用方式：
  - 单用户通过 `rayexp` CLI 提交和查询任务
  - 多用户通过项目内 `rayexp service start` 提供 HTTP 接口

这轮工作的目标不是只让“提交成功”，而是要把下面整条链路都打通：

- `rayexp run`
- `rayexp jobs status`
- `rayexp jobs result`
- HTTP `/experiments/submit`
- HTTP `/jobs/{id}`
- HTTP `/jobs/{id}/result`

## 1. 这次遇到的主要问题

### 1.1 `jobs result` 返回 `404`

现象：

- `rayexp run ...` 返回 `submitted`
- 但后续 `rayexp jobs result <job_id> --view summary` 返回 `HTTP 404`

根因：

- HTTP 提交时带了 `project_dir`
- 但后续 job 查询网关没有把 `project_dir` 继续传给 service
- service 端因此落到了错误的项目上下文，查不到对应 job

修复：

- 给 `ServiceExecutionGateway` 的 job 相关请求统一补上 `project_dir`
- CLI 创建 service gateway 时也传入 `project_dir`

结论：

- 只要是项目化 service 模式，提交和查询必须使用同一份项目上下文

### 1.2 job 失败时外部只看到 `error: null`

现象：

- `jobs result` 显示 `status: failed`
- 但 `error` 是 `null`
- 实际错误只能去远端 Ray worker 日志里翻

根因：

- `ExecutionService.get_job_result()` 在 `project_dir` 查询链路里只返回了 `result/artifacts`
- 没把 `snapshot.error` 和相关 config metadata 带出来

修复：

- 在结果聚合层补回：
  - `error`
  - `submitted_config`
  - `effective_config`
  - `resolved_runtime`

结论：

- 如果 job 结果接口没有把 `snapshot.error` 原样透出，排障成本会非常高

### 1.3 manager actor 启动后，远端 workspace 路径失效

现象：

- managed job actor 启动失败
- 报错类似：
  - `python path 'src' not found in remote workspace ...`
  - 或远端 `resolved_workspaces[*].local_path` 指向客户端旧缓存目录

根因：

- `__prepared_job_config__` 里缓存了客户端先前解析出的 `resolved_workspaces.local_path`
- 这些路径只在之前那台机器 / 那个会话里存在
- manager actor 刷新或切到另一台节点后，这些路径就失效了

修复：

- 在 `_prepare_job_config(...)` 里检测已准备好的 workspace 路径是否仍存在
- 若不存在，则在远端重新执行 `prepare_runtime_config(...)`
- 对仓库内样例项目增加 `repo_relative_path`
- 远端 materialize workspace 时优先使用仓库打包后的相对路径重新构造工作区

结论：

- `prepared_config` 不能盲信
- 只要里面含有带节点局部性的绝对路径，就必须支持远端重物化

### 1.4 job 真正开始跑后，远端 RLlib 依赖缺失

现象：

- job 不再死在 actor 创建期
- 训练开始后很快失败
- 真实错误为：
  - `ModuleNotFoundError: No module named 'fsspec'`
  - `ImportError: Can't import ray.tune`
  - 最终表现为 `RLlib is not available`

根因：

- 远端真正执行任务的 Python 是 `/opt/python31019/bin/python3`
- 不是容器里默认的 `/usr/bin/python`
- 之前集群只通过 `postStart` 热修了一部分包，缺少：
  - `fsspec`
  - `ray.tune` 依赖
  - `torch`
  - `tensorboard`
  - `boto3`
  - 以及 `stable_v2_demo` 依赖链上的若干包

结论：

- 查集群依赖时，必须明确“Ray 实际跑任务用的是哪个 Python”
- 装错解释器，相当于没装

### 1.5 集群重建后，`ray://192.168.99.242:10001` 又连不上

现象：

- 新 head pod 已经起来
- 但本地 `ray.init(address='ray://192.168.99.242:10001')` 超时
- HTTP service 提交也报 `500`

根因：

- 242 宿主机上的 `kubectl port-forward --address 0.0.0.0 service/raycluster-kuberay-head-svc 10001:10001`
  在 head pod 重建后中断了
- Ray cluster 实际正常，但宿主机对外的 `10001` 转发没有恢复

修复：

- 在 242 宿主机重新启动 `kubectl port-forward`

结论：

- 这个集群当前对外可用性不仅依赖 RayCluster 本身
- 还依赖宿主机侧的 `port-forward` 是否跟着 head pod 重建后恢复

### 1.6 service 进程在集群重建后容易留下脏连接状态

现象：

- HTTP 提交返回：
  - `The client has already connected to the cluster with allow_multiple=True`
- 或 service health 看起来还在，但其实连接已经断了

根因：

- 本地 `rayexp service` 进程内部保留了旧的 Ray Client 连接状态
- 集群切换 / head 重建后，这个状态会变脏

修复：

- 停掉项目里的 service
- 再重新从项目目录启动

结论：

- Ray 集群重建后，项目内的本地 service 最好一并重启一次

### 1.7 `jobs logs` 已显示成功，但 `jobs result --view summary` 短时间还停在旧进度

现象：

- `jobs logs` 里已经出现 `status: succeeded`
- 但 `jobs result --view summary` 仍显示 `running (80%)`

根因：

- 状态快照和结果快照的刷新并不是完全同步
- 最终会收敛，但存在短暂延迟

结论：

- 排障时不要只看单一接口
- 建议交叉看：
  - `jobs status`
  - `jobs result`
  - `jobs logs`
  - HTTP `/jobs/{id}`

### 1.8 GPU 训练配置写了，但实际没有使用 GPU

现象：

- 训练配置里已经写了 GPU 参数
- 但 job metadata 里看到：
  - `effective_num_gpus = 0`
  - 或训练实际上仍按 CPU 跑

根因：

- 当前 `stable_v2_demo` 的 RLlib 训练主链仍然是“本地 algorithm 使用 GPU”的路径
- 如果只写：
  - `num_gpus_per_learner`
  - `num_learners`
  这类 learner 配置，而没有给本地 algorithm 配置 `num_gpus`
  那么这条训练链不会真的拿到 GPU

修复：

- 当前推荐写法是：
  - `training.rllib.num_gpus = 1`
  - `training.rllib.num_gpus_per_env_runner = 0`
  - `training.rllib.num_learners = 0`
  - `training.rllib.num_gpus_per_learner = 0`
- 同时在资源策略层补充“如果本地 RLlib algorithm 使用 GPU，而外层 actor 没显式申请 GPU，则自动把外层 actor 申请到同等 GPU”

结论：

- 当前这条训练链路里，真正决定 GPU 是否被训练本体使用的核心字段是 `training.rllib.num_gpus`
- learner 侧 GPU 参数目前不要单独理解成“自动接管训练 GPU”

### 1.9 GPU 训练在第一轮直接报 `numpy.str_`

现象：

- job 能提交
- 训练开始后在 `0%` 附近失败
- 典型错误为：
  - `can't convert np.ndarray of type numpy.str_`

根因：

- 环境返回的 `info` 中带了字符串和 object 结构
- RLlib old-stack multi-GPU 训练路径在把 batch 转 torch tensor 时无法处理这些列

这轮实际看到的典型字段包括：

- `red_reward_mode`
- `action_mode`
- `observation_mode`
- 以及嵌套结构中的 agent name / object 值

修复：

- 训练路径默认不再把环境 `info` 喂给 RLlib batch
- 同时在 postprocess 阶段剔除 `SampleBatch.INFOS`
- 评估路径仍保留 `info`，以兼容 step trace、结果分析和回放

结论：

- 这类错误看起来像“GPU / torch 问题”，本质上是 batch 数据污染问题
- 如果再次看到 `numpy.str_`，优先先查训练 batch 里是否混进了字符串型列

### 1.10 本地已经修了训练代码，但远端仍继续报旧错误

现象：

- 本地调试时 batch 已经干净
- 但远端提交 job 仍然报旧版本错误

根因：

- detached manager actor 的代码版本指纹没有覆盖训练核心文件
- manager 即使重连，也可能继续复用旧代码版本

这轮补入指纹的关键文件包括：

- `src/engine/rllib_env.py`
- `src/engine/training_coordinator.py`
- `src/impl/rllib_rl.py`
- `src/ray_manager.py`

结论：

- 只刷新 service 进程并不一定等于远端 manager 已经更新
- 如果训练核心逻辑变了，manager code version 必须覆盖这些文件，否则很容易出现“本地和远端看到的不是同一份代码”

## 2. 这次做了哪些关键修复

代码侧：

- 修复 service gateway 查询 job 时遗漏 `project_dir`
- 修复 `ExecutionService.get_job_result()` 丢失 `error` / config metadata
- 增加 manager 连接配置瘦身，避免 runtime-heavy payload 干扰 manager reconnect
- 增加远端 workspace 失效检测与 rematerialization
- 增加仓库内项目的 `repo_relative_path` 回退物化
- 修复 RLlib 单智能体训练路径的 `info` 清洗与训练侧 `INFOS` 剔除
- 修复 RLlib 本地 algorithm GPU 资源推断
- 扩大 detached manager 的 code version 指纹覆盖范围
- 修复 `/jobs/{id}` 在 running snapshot 下的 JSON 化问题

集群侧：

- 新增 KubeRay 镜像构建与发布资产：
  - `dockers/ray_cluster/Dockerfile`
  - `dockers/ray_cluster/requirements-kuberay-cluster.txt`
  - `dockers/ray_cluster/verify_cluster_python.py`
  - `dockers/ray_cluster/build_and_rollout_kuberay_image.sh`
- 实际构建并发布：
  - `rayproject/ray:2.54.1-py310.19-custom-r3`
- 将 `default/raycluster-kuberay` 的 head / worker 全部切到 `custom-r3`
- 删除旧的 `postStart` 补包逻辑
- 恢复 242 宿主机的 `10001` 端口转发

## 3. 这次验证通过了什么

### 3.1 Ray 集群可连

已验证：

- 本地 `socket` 可连接 `192.168.99.242:10001`
- `ray.init(address='ray://192.168.99.242:10001')` 成功
- 能读到完整 cluster resources

### 3.2 HTTP 提交和查询链路可用

已验证：

- 通过 HTTP `/experiments/submit` 成功提交 job：
  - `ba139b735e414ed48109425c7ff059fe`
- HTTP `/jobs/{id}` 可查询状态
- HTTP `/jobs/{id}/result` 可返回完整结果

### 3.3 CLI 提交和查询链路可用

已验证：

- `rayexp run experiments/train_eval_sensor_only_sparse_lstm_small.yaml`
  能成功提交任务
- `rayexp jobs status`
  能看到运行中和已完成状态
- `rayexp jobs result`
  能返回 summary / full 结果

### 3.4 `stable_v2_demo` 远端训练评估任务已实际跑通

已验证：

- job `ba139b735e414ed48109425c7ff059fe`
  最终状态为 `succeeded`
- 训练完成后进入评估，日志中可看到完整 `evaluate_episode`
- 最终 `jobs status` 与 HTTP `/jobs/{id}` 都显示 `job completed`

## 4. 这次最重要的经验

### 4.1 远端依赖不要再靠 `postStart` 热修

原因：

- 不稳定
- 重建慢
- 容易漏装
- 不利于判断“这个集群当前到底是什么环境”

推荐做法：

- 直接维护 Ray 镜像
- 把 `stable_v2_demo` 的公共运行依赖预装进去

### 4.2 端口转发是当前部署的一部分，不是临时小动作

当前这套部署里：

- `ray://192.168.99.242:10001`
  实际依赖 242 宿主机上的 `kubectl port-forward`

所以：

- head pod 一旦重建
- 必须同步检查 `10001` 转发是否还活着

### 4.3 service 必须从项目目录启动

推荐：

- 在真实项目目录里执行：
  - `rayexp service start`

不推荐：

- 在仓库根目录直接起 service 再去操作样例项目

原因：

- 项目上下文不同
- `project_dir`、job store、artifact 路径、runtime_extensions 都会受影响

### 4.4 HTTP / CLI / job manager 的项目上下文必须保持一致

这次 404 和查不到 job 的根本原因之一就是：

- 提交和查询没有用同一个 `project_dir`

后续如果再出现“能提交但查不到”的问题，优先先查这一层。

### 4.5 查失败原因时，优先顺序要调整

推荐顺序：

1. `jobs result --view full`
2. `jobs status --json`
3. `jobs logs`
4. HTTP `/jobs/{id}` / `/jobs/{id}/result`
5. 远端 head / worker 日志

不要一上来就只盯 `summary` 视图，因为它天然会裁剪很多信息。

## 5. 现在的已知遗留项

### 5.1 `jobs result --view summary` 存在短暂滞后

现状：

- 最终能收敛
- 但完成瞬间可能比 `jobs logs` / `jobs status` 慢一步

影响：

- 不影响任务真正执行
- 但会影响使用感知和自动化断言稳定性

建议：

- 后续单独排查结果快照的刷新时序

### 5.2 `service start` 的 warmup 仍然不建议默认开启

现状：

- `--no-warmup` 这条路径更稳定
- warmup 相关的 Ray Client specific-server 启动在当前集群上仍不够稳

建议：

- 当前项目实际使用时优先：
  - `rayexp service start --no-warmup`

## 6. 后续操作建议

如果后面再做类似变更，建议按这个顺序：

1. 先确认远端依赖是否应该放镜像，而不是 `runtime_env` 或 `postStart`
2. 如果重建了 head pod，立即恢复 `10001` 端口转发
3. 重启项目内本地 service，清理旧 Ray Client 状态
4. 先测：
   - socket 连通
   - `ray.init(...)`
5. 再测：
   - HTTP `/experiments/submit`
   - HTTP `/jobs/{id}`
   - HTTP `/jobs/{id}/result`
6. 最后再测：
   - `rayexp run`
   - `rayexp jobs status`
   - `rayexp jobs result`

这样能最短路径定位问题到底在：

- 集群
- 宿主机转发
- 本地 service
- job manager
- 还是结果聚合层
