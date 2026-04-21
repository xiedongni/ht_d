# 242 集群卫星任务 HTTP / CLI / 数据接口实操教程

本文档整理当前项目在 `242` 集群上的一条完整使用链路，重点覆盖：

- 单实验训练与评估
- 想定实验，即参数矩阵批量实验
- 已有评估数据查询
- 评估数据导出为 CSV

本文按功能分类，并且每个功能分别说明：

- HTTP 怎么用
- CLI 怎么用

样例 JSON 和查询样例统一放在：

- [examples/http_examples/README.md](../examples/http_examples/README.md)

接口与样例边界的详细说明放在：

- [http_examples_guide.md](http_examples_guide.md)
- [http_api_guide.md](http_api_guide.md)

如果你需要详细理解项目配置如何被解析、`storage` 各层的职责边界、`sweep` 为什么会提交成多个 job，以及 `parallelism` 里哪些字段当前只是声明信息，请结合阅读：

- [guides/config-resolution-reference.md](guides/config-resolution-reference.md)
- [architecture/parallelism.md](architecture/parallelism.md)

## 目录

1. [环境与前提](#1-环境与前提)
2. [功能总览](#2-功能总览)
3. [压缩传输推荐](#3-压缩传输推荐)
4. [单实验训练与评估](#4-单实验训练与评估)
5. [想定实验：参数矩阵与批量提交](#5-想定实验参数矩阵与批量提交)
6. [查询已有评估数据](#6-查询已有评估数据)
7. [导出评估数据为 CSV](#7-导出评估数据为-csv)
8. [一条真实的 HTTP 到 CLI 联动链路](#8-一条真实的-http-到-cli-联动链路)
9. [常见问题与边界](#9-常见问题与边界)

## 1. 环境与前提

本文对应的现场环境：

- HTTP 服务：`http://192.168.99.242:18083`
- Ray 集群：`ray://192.168.99.242:10001`
- MinIO：`http://192.168.99.242:9000`
- MinIO bucket：`ht-artifacts`
- Redis：`redis://192.168.99.242:24381/0`

健康检查：

```bash
curl -sS http://192.168.99.242:18083/health
```

已验证服务返回：

```json
{
  "success": true,
  "message": "ok",
  "data": {
    "service": "rayrl",
    "status": "up",
    "ready": true
  }
}
```

如果需要先根据导出的依赖文件补齐 Python 依赖，可以使用：

项目根目录依赖安装：

```bash
pip install -r /workspace/RayRL_2/HT-EXP/requirements.txt
```

示例项目依赖安装：

```bash
pip install -r /workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/requirements.txt
```

如果当前使用的是指定 conda 环境，推荐显式在目标环境中执行：

```bash
conda run --no-capture-output -n marl_ray_310 \
  python -m pip install -r /workspace/RayRL_2/HT-EXP/requirements.txt
```

在真正提交任务前，推荐先做一次 CLI 侧的项目 / 集群检查，尤其是在切换终端、切换 conda 环境、或重新绑定远程服务之后。

推荐检查命令：

```bash
rayexp env status --json
rayexp env status --check --json
rayexp ray status --json
rayexp service status --json
rayexp service health --json
rayexp doctor --json
```

关注以下字段：

- `summary.execution_mode`
  当前项目到底按 `direct` 还是 `service` 模式运行
- `summary.python_matches_project_preference`
  当前 CLI 所在 Python / conda 环境是否和项目配置一致
- `ray.effective_backend`
  当前会连远程集群、使用本地常驻 Ray，还是会退回本地临时 Ray
- `ray.configured_address_reachable`
  配置里的 Ray 地址在网络层是否可达
- `ray.configured_client_compatible`
  当前 Python 环境是否真的能 attach 到该 Ray
- `daemon.running`
  `rayexp env status` 返回里当前项目的本地持久 service 底层进程是否已经启动
- `daemon.health.health.data.startup.ray_warmup`
  `rayexp env status` 返回里本地持久 service 后台 Ray 预热是否完成，是否还在 `pending`，或者已经失败
- `service.health.reachable`
  项目配置的 HTTP service 地址是否可达

补充说明：

- 这些命令在探测远程 Ray 或 HTTP service 时，会先在 stderr 输出类似“正在检查 Ray 连接”“正在探测 HTTP service”的即时提示
- 如果只想看异常项，而不想看完整状态，优先使用 `rayexp env status --check --json`

对于“本地 CLI + 远程 Ray 集群”的组合，当前推荐工作流是：

```bash
rayexp ray connect --address ray://192.168.99.242:10001 --json
rayexp service start --json
rayexp service status --json
```

说明：

- 现在新的 `rayexp init --profile cli` / `rayexp adopt --profile cli` 项目，默认就会写入 `system.execution.direct.persistent_client=true`、`system.execution.daemon.enabled=true`、`system.execution.daemon.auto_start=true`
- 同时也会默认写入 `system.job_store.root_dir=./artifacts/job_store` 和 `system.job_store.index.root_dir=./artifacts/job_store/index`
- 旧的 `daemon` CLI 已移除，现在统一用 `service`
- 配置里仍然保留 `system.execution.daemon.*` 这组字段，用来描述 direct 模式下的本地持久 service 行为；这属于内部兼容层，不再对应独立的 CLI 命令
- 底层仍复用同一套本地持久 service 机制，CLI 和 HTTP 走同一套后端执行链路
- `service start` 成功表示本地服务已经起来；如果 `ray_warmup` 仍在 `pending` 或失败，会继续体现在 `service health` 里，而不是把整个服务启动直接判死
- 之后再执行 `rayexp run`、`rayexp jobs result`、`rayexp artifacts ...` 这类命令时，CLI 会复用这个本地持久 service
- 如果项目里已经开启了 `system.execution.direct.persistent_client=true`，而且 `system.execution.daemon.auto_start=true`，那么这些命令在发现底层服务未启动时会自动拉起它
- 也正因为默认带了 `job_store + index`，即使 manager actor 被刷新，或者你换了一个新的 CLI 进程，`rayexp jobs result` 也仍然可以优先从持久化索引里恢复 job

再补一条使用建议：

- 如果你只是想用 CLI 直接提交任务，通常不需要手工先执行 `rayexp service start`
- 只有当你希望显式查看本地持久 service 状态、预热结果、日志，或者想把它当作一个独立后台进程管理时，才需要手工使用 `service start/stop/status`
- direct 模式下只要项目配置开启了 `persistent_client + system.execution.daemon.auto_start=true`，CLI 在需要时会自动拉起底层 service

建议在运行下面这类命令前先确认状态正确：

```bash
rayexp adopt \
  --mode service \
  --service-base-url http://192.168.99.242:18083 \
  --ray-address ray://192.168.99.242:10001 \
  --python-conda-env marl_ray_310 \
  --json
```

说明：

- `adopt` / `init` 修改的是项目配置，不是一次性命令行临时参数
- 一旦写入 `.rayexp/project.yaml`，后续只要命令绑定的是该项目，就会读取这些默认值
- `activate` 只负责把当前 shell 绑定到某个项目，不会替代项目配置本身

任务结束后，如果不再需要本地持久 service，可以关闭：

```bash
rayexp service stop --json
```

说明：

- `service stop` 只负责停掉当前本地后台服务进程
- direct 模式是否继续自动拉起服务，仍由项目里的 `system.execution.direct.persistent_client` 和 `system.execution.daemon.auto_start` 控制
- 如果你希望彻底关闭 direct 模式下的自动路由，需要修改项目配置，而不是依赖一个单独的 CLI `keep-config` 开关

如果当前项目需要补充 Python 依赖清单，但不希望手工维护固定的 `requirements.txt`，可以直接导出：

```bash
rayexp project export-requirements --json
```

默认会写入项目根目录下的 `requirements.txt`。如果项目配置了 `system.python.conda_env`，CLI 会优先尝试基于该环境导出依赖。

如果你希望：

- 提交完成后换一个 CLI 进程还能继续查这个 job
- manager actor 被刷新后，`rayexp jobs result` 仍然能恢复旧任务
- HTTP / CLI 共用同一套持久化 job 查询链路

那就需要在项目配置里开启 `system.job_store`。

推荐配置：

```yaml
system:
  job_store:
    enabled: true
    backend: filesystem
    root_dir: ./artifacts/job_store
    index:
      root_dir: ./artifacts/job_store/index
      shard_count: 256
      authoritative: true
```

更详细的设计说明见：

- [architecture/job_state_store.md](architecture/job_state_store.md)

如果你已经在使用新的 CLI 项目模板，通常不需要再手工补这一段；这里只是把默认生成的配置显式展开，便于理解和排查。

## 2. 功能总览

当前推荐的使用分工如下：

| 功能 | HTTP | CLI |
| --- | --- | --- |
| 单实验训练 / 评估 / 运行 | 直接提交执行 JSON | `rayexp run <experiment>` |
| 想定实验 / 参数矩阵 | 纯 HTTP 当前没有“自动展开 sweep”的专用接口，需客户端预展开后逐个提交 | 推荐使用 `experiment.sweep` + `rayexp run` |
| 查询已有评估列表 | `/data/evaluations/query` | 当前没有完全等价的通用 CLI 查询命令 |
| 查看某条评估详情 | `/data/evaluations/detail` | 对已知 `job_id` 可用 `rayexp jobs result` |
| 查看 / 下载 step 数据 | `/data/evaluations/step-trace/download` | `rayexp jobs step-trace` 适合已知 `job_id` 的读取 |
| 导出 CSV | `/data/evaluations/export/csv` | `rayexp data export-csv <query_ref>` |

这一分工的核心原则是：

- 执行类能力以 HTTP 和 CLI 都可用为目标
- 数据类能力当前以 HTTP 为主，因为它更适合前端、脚本和批量分析
- CLI 当前已经补齐 CSV 导出，但“任意条件查询已有数据”的完整包装还主要在 HTTP

## 3. 压缩传输推荐

当前 HTTP 服务支持的是响应压缩，不是请求体 gzip 压缩。

推荐实践：

- 所有可能返回较大 JSON 的 HTTP 查询，都统一使用 `curl --compressed`
- 或显式加 `-H 'Accept-Encoding: gzip'`
- 不要把请求 JSON 自己先压缩再发送

最常见的适用接口：

- `/data/evaluations/query`
- `/data/evaluations/detail`
- `/jobs/{job_id}`
- `/jobs/{job_id}/result`
- `/jobs`

推荐写法：

```bash
curl --compressed -sS -X POST 'http://192.168.99.242:18083/data/evaluations/query' \
  -H 'Content-Type: application/json' \
  -H 'Accept-Encoding: gzip' \
  --data @examples/http_examples/data/query_evaluations_minio.json
```

说明：

- 当响应体较小，服务端可能不会压缩，这是正常行为
- 对 `step-trace/download` 这类下载接口，压缩由接口本身控制，不依赖全局 JSON gzip

CLI 侧不需要手工设置这些头。

- direct 模式下没有 HTTP 传输层
- service 模式下 CLI 当前走 Python 请求库访问 HTTP，但压缩细节由 HTTP 客户端和服务端自行协商

## 4. 单实验训练与评估

这一节讨论的是“提交一组明确配置，运行一个训练或评估任务”。

### 3.1 HTTP 用法

推荐优先使用当前样例：

- [http_tutorial_quick_minio_train.json](../examples/http_examples/requests/tutorial/http_tutorial_quick_minio_train.json)
- [http_tutorial_quick_minio_evaluate.json](../examples/http_examples/requests/tutorial/http_tutorial_quick_minio_evaluate.json)
- [http_evaluate_satellite_gaussian_multiplicative_noise.json](../examples/http_examples/requests/tutorial/http_evaluate_satellite_gaussian_multiplicative_noise.json)
- [http_evaluate_with_full_step_trace.json](../examples/http_examples/requests/tutorial/http_evaluate_with_full_step_trace.json)

#### 训练

提交命令：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/train/async' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/requests/tutorial/http_tutorial_quick_minio_train.json
```

这份样例采用当前推荐写法：

- `environment` 只保留环境入口字段
- `simulation` 单独放底层仿真参数
- 服务端执行前会自动桥接成兼容运行配置

当前推荐的最小结构是：

```json
{
  "config": {
    "task": "train",
    "environment": {
      "module": "src.envs.ob_gym_multi_satellite",
      "class": "MultiAgentOrbitalSatelliteGraphEnv",
      "training_agent_key": "red_0",
      "multi_agent_env": true
    },
    "simulation": {
      "simulation_backend": {
        "module": "src.envs.satellite_backends",
        "class": "OrbitalMechanicsSimulationBackend"
      },
      "action_mode": "thruster_control",
      "observation_mode": "hybrid",
      "max_episode_steps": 24,
      "dt": 10.0
    }
  }
}
```

已真实验证的训练作业：

- `job_id = 9b0d70e6732746f280966af4431ee062`
- 状态：`succeeded`
- 模型输出：
  `s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/9b0d70e6732746f280966af4431ee062/train/checkpoints/model.zip`

#### 评估

提交命令：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/evaluate' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/requests/tutorial/http_tutorial_quick_minio_evaluate.json
```

对应的模型输入来自上一节训练产物：

```text
s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/9b0d70e6732746f280966af4431ee062/train/checkpoints/model.zip
```

已真实验证的评估作业：

- `job_id = f96e3ec2dbe84f9bbcc1e34229979603`
- `win_rate = 0.125`
- `success_rate = 0.125`
- `num_episodes = 8`
- `mean_episode_length = 21.875`

#### 只在评估阶段加入高斯乘法噪声

如果你希望模型本身不变，只在评估时污染训练智能体的观测，可以直接使用：

- [http_evaluate_satellite_gaussian_multiplicative_noise.json](../examples/http_examples/requests/tutorial/http_evaluate_satellite_gaussian_multiplicative_noise.json)

提交命令：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/evaluate' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/requests/tutorial/http_evaluate_satellite_gaussian_multiplicative_noise.json
```

这个样例的关键配置是：

- `task = evaluate`
- `environment.wrappers` 中增加 `ObservationNoiseWrapper`
- `distribution = gaussian`
- `mode = multiplicative`

注意：

- 这个 JSON 里的 `model_path` 是占位值，必须改成真实模型路径
- 推荐优先使用 `s3://...`、`http://...` 或服务端可直接访问的绝对路径
- 当前卫星样例启用了 `use_compute_graph_proxy: true`，因此这个 wrapper 会作用在训练智能体暴露给评估器的观测上

#### 开启完整 step trace

如果希望在评估时同时导出：

- `observation`
- `action`
- `info`

直接使用：

- [http_evaluate_with_full_step_trace.json](../examples/http_examples/requests/tutorial/http_evaluate_with_full_step_trace.json)

对应开关在：

```json
{
  "evaluation": {
    "step_trace": {
      "enabled": true,
      "include_observation": true,
      "include_action": true,
      "include_info": true,
      "include_frame": false
    }
  }
}
```

### 3.2 CLI 用法

CLI 更适合：

- 本地项目式管理
- 模块化配置
- 与当前项目实验文件、sweep、项目依赖一起使用

如果当前项目已经接入到 `242` HTTP 服务：

```bash
rayexp adopt \
  --mode service \
  --service-base-url http://192.168.99.242:18083 \
  --ray-address ray://192.168.99.242:10001 \
  --python-conda-env marl_ray_310 \
  --json
```

之后可直接提交实验文件，例如：

```bash
rayexp run experiments/eval_http_query_remote_minio_demo.yaml --json
```

### 3.3 训练并行、仿真并行和 GPU 的当前写法

这部分很容易混淆，建议直接按“当前代码真实生效的接口”来写。

#### 训练并行

当前 RLlib 训练真正消费的是：

- `training.rllib.num_env_runners`
- `training.rllib.num_envs_per_env_runner`
- `training.rllib.num_cpus_per_env_runner`

而不是：

- `parallelism.training_parallelism.num_env_runners`

后者当前主要还是声明和展示用途，不会自动覆盖 RLlib 配置。

#### 仿真并行

当前卫星传播真正消费的是：

- `environment.propagation_backend`
- `environment.propagation_workers`
- `environment.propagation_ray_remote_args`

而不是：

- `parallelism.simulation_parallelism.mode`

例如，如果你想明确指定本地顺序传播，当前更推荐直接写：

```yaml
environment:
  propagation_backend: sequential
  propagation_workers: 1
```

如果你想走 Ray task：

```yaml
environment:
  propagation_backend: ray_tasks
  propagation_workers: 4
```

#### 项目级并发保护

如果你担心某个实验把外层 RLlib runner 并发和环境内部 Ray 并发叠加得过高，当前推荐在项目的 `.rayexp/project.yaml` 里增加项目级 guard，而不是偷偷改实验配置。

例如：

```yaml
system:
  runtime_guards:
    parallelism:
      enabled: true
      mode: warn
      max_estimated_inner_workers: 64
      max_estimated_total_workers: 96
```

这里的语义是：

- `mode: off`
  不检查
- `mode: warn`
  超过阈值时，在 `render` / `run` / HTTP submit 结果里返回 warning
- `mode: strict`
  超过阈值时直接拒绝提交

它不会自动把：

- `training.rllib.num_env_runners`
- `environment.propagation_backend`
- `environment.propagation_workers`

改成别的值。

它只是根据最终渲染出来的配置，估算类似下面这类风险：

- 外层 `num_env_runners * num_envs_per_env_runner`
- 内层 `propagation_backend: ray_actors` 带来的环境内部 Ray actor 并发

这对于卫星环境尤其有用，因为一个看起来“只有 32 个 env runners”的实验，实际可能还叠加了大量环境内部 Ray actor。

#### GPU 训练

当前 `stable_v2_demo` 的 RLlib 训练正确写法推荐是：

```yaml
training:
  rllib:
    num_env_runners: 2
    num_envs_per_env_runner: 2
    num_cpus_per_env_runner: 1

    num_gpus: 1
    num_gpus_per_env_runner: 0
    num_learners: 0
    num_gpus_per_learner: 0
```

原因是当前样例主链仍然走“本地 algorithm 使用 GPU”的路径，而不是分布式 learner GPU 路径。

如果你写成：

```yaml
training:
  rllib:
    num_gpus: 0
    num_learners: 0
    num_gpus_per_learner: 1
```

那么这块 GPU 实际上不会被当前训练链消费。

#### 如何确认 GPU 真的在用

推荐提交后检查：

```bash
rayexp jobs status <job_id> --json
```

关注结果里的：

- `metadata.resolved_runtime.ray.effective_num_gpus`
- `metadata.resolved_runtime.ray.inner_uses_gpu`
- `metadata.resolved_runtime.ray.inner_uses_local_algorithm_gpu`

当前正确使用 GPU 的典型结果应该类似：

- `effective_num_gpus = 1.0`
- `inner_uses_gpu = true`
- `inner_uses_local_algorithm_gpu = true`

更详细的说明见：

- [guides/config-resolution-reference.md](guides/config-resolution-reference.md)
- [architecture/parallelism.md](architecture/parallelism.md)
- [reference/config_model.md](reference/config_model.md)

### 蓝方策略模块化

详细说明见：

- [blue-policy-guide.md](guides/blue-policy-guide.md)

当前 `examples/stable_v2_demo` 的卫星项目样例，蓝方策略已经按项目模块化方式拆开：

- 策略实现放在 [blue_policies.py](../examples/stable_v2_demo/src/demo_ext/blue_policies.py)
- 策略配置放在 [satellite_greedy_impulse_v1.yaml](../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml) 和 [satellite_random_impulse_v1.yaml](../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml)
- 实验层通过 `experiment.blue_policy` 选择蓝方策略，而不是继续把 `blue_0` 写死在 `simulation.agents`

推荐理解成三层：

- 项目源码层：在 `src/demo_ext/blue_policies.py` 实现蓝方策略逻辑
- 模块配置层：在 `configs/blue_policies/*.yaml` 里声明 `module/class/name/params`
- 实验选择层：在实验文件里通过 `experiment.blue_policy` 选择要挂载的蓝方策略

如果策略实现来自项目源码，例如 `demo_ext.blue_policies`，实验配置里不要再写 `runtime_extensions.workspaces: []`。空 workspace 只适合代码已经预装在 HTTP 服务和 Ray 集群环境里的情况；否则提交阶段的本地校验和实际运行阶段都无法导入项目模块。

也就是说，环境本身不再硬编码某个蓝方启发式策略；环境负责暴露运行所需接口，蓝方策略则作为一个独立模块装配到运行时 `environment.agents.blue_0`。

例如当前主训练样例：

- [train_eval_sensor_only_sparse_lstm.yaml](../examples/stable_v2_demo/experiments/train_eval_sensor_only_sparse_lstm.yaml)

已经显式写成：

```yaml
experiment:
  environment: satellite_1v1_sensor_only_sparse_env
  blue_policy: satellite_greedy_impulse_v1
```

如果你想先确认蓝方策略是否已经正确展开到运行时配置，可以直接渲染查看：

```bash
rayexp config render experiments/train_eval_sensor_only_sparse_lstm.yaml --view summary
```

关注点：

- `effective_config.blue_policy`
  仍然保留实验层声明，方便追踪来源
- `submitted_config.environment.agents.blue_0`
  这是最终实际执行时使用的蓝方策略配置
- 渲染后的 `submitted_config` 顶层不再保留原始 `blue_policy` 字段，因为它已经被展开进运行时环境配置

当前样例目前已经实现多种蓝方策略，其中最常用的几类是：

- 基础逃逸：`SatelliteGreedyImpulsePolicy`
- 随机对照：`satellite_random_impulse_policy`
- 侧向机动：`SatelliteTangentialEscapePolicy`
- 交替侧向机动：`SatelliteZigZagEscapePolicy`
- 距离切换策略：`SatelliteDistanceSwitchPolicy`
- 加权组合策略：`SatelliteWeightedMixturePolicy`

如果你只想切换蓝方策略，不改环境、任务和算法，可以直接换成：

- [eval_sensor_only_sparse_lstm_random_blue.yaml](../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_random_blue.yaml)

或者把实验里的这一行改成：

```yaml
blue_policy: satellite_random_impulse_v1
```

如果需要对同一个蓝方策略做参数 sweep，路径写法也是显式的：

- `blue_policy.params.action_gain`

例如：

```yaml
experiment:
  sweep:
    blue_policy.params.action_gain:
      kind: values
      values: [0.5, 1.0, 1.5]
```

如果你想比较不同蓝方策略，而且这些策略的参数结构不一致，当前推荐直接 sweep `blue_policy_ref`：

```yaml
experiment:
  sweep:
    blue_policy_ref:
      kind: values
      values:
        - satellite_greedy_impulse_v1
        - satellite_tangential_escape_v1
        - satellite_distance_switch_v1
```

推荐原则：

- 比较不同策略：`blue_policy_ref`
- 调同一个策略的参数：`blue_policy.params.xxx`

这样可以避免把不同策略的参数字段混进同一个笛卡尔积里。

对应到当前样例，下面这些路径是最常用的：

- [blue_policies.py](../examples/stable_v2_demo/src/demo_ext/blue_policies.py)
- [satellite_greedy_impulse_v1.yaml](../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml)
- [satellite_random_impulse_v1.yaml](../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml)
- [train_eval_sensor_only_sparse_lstm.yaml](../examples/stable_v2_demo/experiments/train_eval_sensor_only_sparse_lstm.yaml)
- [eval_sensor_only_sparse_lstm_random_blue.yaml](../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_random_blue.yaml)

这里要注意一个边界：

- `experiment.blue_policy` 是项目实验渲染层能力
- 适用于 `rayexp run <experiment>`，以及 HTTP 的项目化提交 `project_dir + experiment_ref`
- 如果你直接提交原始 HTTP JSON 执行配置，当前仍应提供展开后的运行时兼容配置，而不是只写一个蓝方策略名字

当前 CLI 的设计特点：

- CLI 不再通过命令名区分 `train`、`evaluate`、`train_and_evaluate`
- 实际任务类型由实验文件中的 `experiment.task` 决定

例如：

- `task: train`
- `task: evaluate`
- `task: train_and_evaluate`

## 5. 想定实验：参数矩阵与批量提交

这一节讨论的是“在一份实验定义中写多组参数，然后按笛卡尔积展开多个实验”。

### 4.1 当前推荐方式

当前推荐使用项目实验配置里的 `experiment.sweep`。

样例文件：

- [train_demo_sweep.yaml](../examples/stable_v2_demo/experiments/train_demo_sweep.yaml)

内容示例：

```yaml
name: train_demo_sweep

experiment:
  task: train
  environment: demo_counter_env
  task_definition: demo_reward_task
  algorithm: rllib_ppo_tiny
  storage: local_default
  sweep:
    training.total_timesteps:
      kind: values
      values: [2000, 4000]
    training.lr:
      kind: values
      values: [0.0001, 0.0003]
```

这个配置会展开成 `2 x 2 = 4` 个实验变体。

### 4.2 参数解释

`experiment.sweep` 的键和值语义如下：

- 键
  是“渲染后运行配置”的点路径，例如 `training.total_timesteps`
- 值
  必须是显式描述符，用来声明这个路径是参数矩阵维度，而不是普通配置值

这里要特别注意：

- sweep 路径不是看原始模块文件写在哪个 YAML，而是看 `rayexp config render` 之后的最终运行配置路径
- 当前项目里，算法字段通常落在 `training.xxx`
- 环境本体和仿真字段通常落在 `environment.xxx`
- 任务模块字段会落在 `environment.task.xxx`

对你最容易混淆的两类字段，可以直接按下面记：

- `have_sun` 这类环境/仿真字段，用 `environment.have_sun`
- `observation.components`、`reward.capture_bonus` 这类任务字段，用 `environment.task.observation.components`、`environment.task.reward.capture_bonus`

也就是说：

- 如果你想 sweep `have_sun`，写 `environment.have_sun`
- 如果你想 sweep 任务里的观测组件，写 `environment.task.observation.components`

不要写成统一规则：

- 不是所有环境相关字段都写 `environment.task.xxx`
- 也不是所有环境相关字段都写 `environment.xxx`

最稳妥的做法是先执行一次：

```bash
rayexp config render experiments/<your_experiment>.yaml
```

直接看最终渲染结果里这个字段到底出现在哪个路径，再把那个路径填进 `experiment.sweep`

当前推荐并要求使用以下写法：

1. 离散候选值

```yaml
training.total_timesteps:
  kind: values
  values: [200000, 400000]
```

2. 范围迭代

```yaml
training.train_batch_size:
  kind: range
  start: 1024
  stop: 4096
  step: 1024
```

3. 候选值本身就是列表

```yaml
environment.task.observation.components:
  kind: values
  values:
    - [relative_state, action_mask]
    - [sensor_tracks, action_mask]
```

范围迭代当前采用闭区间语义：

- 如果按步长刚好能到 `stop`
- 则 `stop` 会被包含

### 4.3 CLI 怎么用

推荐命令：

```bash
rayexp run experiments/train_demo_sweep.yaml
```

如果需要先看展开结果，再决定是否提交：

```bash
rayexp config render experiments/train_demo_sweep.yaml
rayexp config render experiments/train_demo_sweep.yaml --view summary
```

这里要区分两个命令：

- `rayexp config render`
  返回的是渲染结果；默认是完整结构，适合检查 sweep 是否被正确展开；如果只关心交叉变量，推荐 `--view summary`
- `rayexp run`
  才会真正提交任务；如果 sweep 被成功展开，返回的不再是单个 `job_id`，而是一个 batch 摘要

如果你的目的只是确认两件事：

- sweep 路径写得对不对
- 参数有没有正确进入渲染配置

那先执行下面这个命令就够了：

```bash
rayexp config render experiments/train_demo_sweep.yaml --view summary
```

只有当你确认要真正启动训练时，才执行：

```bash
rayexp run experiments/train_demo_sweep.yaml
```

可以把它理解成两步：

1. `config render --view summary`
   先做“参数检查 / 展开检查”
2. `run`
   再做“真正提交训练”

真正的 batch 摘要字段包含：

- `mode: batch`
- `count`
- `items[].variant_index`
- `items[].variant_name`
- `items[].sweep_values`
- `items[].job_id`

这几个字段的含义：

- `variant_index`
  第几个展开变体
- `variant_name`
  自动生成的简短标签，便于识别
- `sweep_values`
  当前这个变体实际使用的 sweep 取值
- `job_id`
  该变体最终对应的任务 id

### 4.4 HTTP 怎么用

这里要特别说明当前边界。

当前 HTTP 服务的普通执行 JSON：

- 不会自动把任意列表字段当成 sweep
- 不会自动把 `environment.xxx: [a, b]` 展开成多个任务

也就是说，下面这种思路当前不是服务端默认能力：

```json
{
  "config": {
    "training": {
      "total_timesteps": [2000, 4000]
    }
  }
}
```

它不会自动变成两个任务。

如果必须通过 HTTP 做想定实验，当前有两种可行方式：

1. 调用方在客户端先展开参数矩阵，再逐个调用 `POST /jobs/submit`
2. 使用 CLI 的 `experiment.sweep`，但把 CLI 工作在 `service` 模式，让它经由 HTTP 服务提交

这也是当前最推荐的做法：

- sweep 的展开交给 CLI / 项目实验渲染层
- 真正的单任务提交仍通过 HTTP `/jobs/submit`

其底层行为是：

- CLI 先把 sweep 展开为多个变体
- 然后逐个调用 HTTP `/jobs/submit`
- HTTP 端仍然只处理单个任务配置

### 4.5 想定实验的设计边界

当前建议遵守两条规则：

1. 普通配置中的列表字段仍然视为普通列表字段，不自动解释为 sweep
2. 如果要做参数矩阵实验，显式使用 `experiment.sweep.<path>`

这样做的原因是避免二义性，例如：

- 有些字段本来就应该是列表
- 如卫星名字列表、传感器列表、推进器列表
- 这些字段如果被误识别为 sweep，会破坏正常配置语义

## 6. 查询已有评估数据

这一节讨论的是“不重新训练、不重新评估，只查询已经存在的 artifact”。

### 5.1 HTTP：查询评估列表

示例文件：

- [query_evaluations_minio.json](../examples/http_examples/data/query_evaluations_minio.json)

调用方式：

```bash
curl --compressed -sS -X POST 'http://192.168.99.242:18083/data/evaluations/query' \
  -H 'Content-Type: application/json' \
  -H 'Accept-Encoding: gzip' \
  --data @examples/http_examples/data/query_evaluations_minio.json
```

这个接口适合做：

- 历史评估列表
- 按条件筛选
- 前端分页

#### 查询请求字段说明

- `roots`
  必填。要扫描的数据根，可以是本地路径、挂载路径、`artifact_index.json`，或 `s3://bucket/prefix`
- `storage`
  当 `roots` 里有对象存储路径时必填
- `filters`
  可选。筛选条件
- `recursive`
  可选。默认 `true`
- `sort_by`
  排序字段
- `sort_order`
  `asc` 或 `desc`
- `offset`
  分页偏移
- `limit`
  返回条数
- `group_by`
  当前主要按 `job_id` 聚合
- `include_artifact_index`
  是否把完整 artifact index 放回
- `include_evaluation_results`
  是否把完整 evaluation results 放回

#### `filters` 支持键

- `job_ids`
- `tasks`
- `storage_backends`
- `has_step_trace`
- `has_service_log`
- `has_coordinator_log`
- `has_evaluation_dir`
- `text`
- `min_win_rate`
- `max_win_rate`
- `min_success_rate`
- `max_success_rate`
- `min_mean_reward`
- `max_mean_reward`
- `min_mean_episode_length`
- `max_mean_episode_length`
- `min_num_episodes`
- `max_num_episodes`
- `created_after`
- `created_before`

已真实验证的一条查询是：

- 根路径：`s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs`
- `tasks = evaluate`
- `job_id = f96e3ec2dbe84f9bbcc1e34229979603`
- `has_step_trace = true`
- `min_win_rate = 0.1`

### 5.2 HTTP：查看某条评估详情

示例文件：

- [detail_evaluation_minio.json](../examples/http_examples/data/detail_evaluation_minio.json)

调用方式：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/data/evaluations/detail' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/data/detail_evaluation_minio.json
```

这个接口会返回：

- 统一后的评估摘要 record
- 可选的 `artifact_index`
- 可选的 `evaluation_results`
- 可选的 `step_trace` 预览

`step_trace` 请求参数支持：

- `episode`
- `start_step`
- `end_step`
- `limit`

### 5.3 HTTP：下载原始 step trace

示例文件：

- [download_step_trace_minio.json](../examples/http_examples/data/download_step_trace_minio.json)

调用方式：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/data/evaluations/step-trace/download' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/data/download_step_trace_minio.json \
  -o evaluation_steps.jsonl.gz
```

这个接口返回的是文件流，而不是 JSON。

当前适合的场景：

- step 数据量大
- 需要离线分析
- 不希望服务端先把全部 step 组装成一个大数组

### 6.4 CLI：通用查询与按 job 查询

CLI 现在已经支持通用评估数据查询：

```bash
rayexp data query examples/http_examples/data/query_evaluations_minio.json --json
```

这条命令与 HTTP `/data/evaluations/query` 使用同一份查询文件，适合：

- 先筛选有哪些评估记录
- 在 direct 或 service 模式下都复用同一份 payload

如果已经知道 `job_id`，仍可继续使用 job 视角命令：

```bash
rayexp jobs status <job_id> --json
rayexp jobs result <job_id> --view summary --json
rayexp jobs step-trace <job_id> --episode 1 --start-step 1 --end-step 10 --limit 20 --json
```

它们分别适合：

- `jobs status`
  看任务当前状态
- `jobs result`
  看结果摘要、指标和 artifact 路径
- `jobs step-trace`
  读取这条任务的 step trace 片段

`rayexp data query` 和 job 视角命令的区别：

- `data query`
  面向“历史评估库扫描”
- `jobs result`
  面向“已知 job 的结果读取”

## 7. 导出评估数据为 CSV

这一节讨论的是“把已有评估记录或 step 级数据导出成关系型表格”。

### 7.1 HTTP：导出 CSV

示例文件：

- [export_evaluations_csv_minio.json](../examples/http_examples/data/export_evaluations_csv_minio.json)

调用方式：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/data/evaluations/export/csv' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/data/export_evaluations_csv_minio.json
```

### 7.2 HTTP：CSV 导出字段说明

顶层结构如下：

```json
{
  "roots": [],
  "storage": {},
  "filters": {},
  "query": {},
  "output": {}
}
```

#### `roots`

- 必填
- 表示要扫描的评估数据根

#### `storage`

- 可选
- 当 `roots` 或 `output.path` 涉及对象存储时需要提供

#### `filters`

- 可选
- 先做“记录发现阶段”的粗过滤
- 支持键与 `/data/evaluations/query` 相同

#### `query`

这是核心部分，支持：

- `from`
- `select`
- `where`
- `group_by`
- `having`
- `order_by`
- `offset`
- `limit`

##### `query.from`

当前支持两种数据集：

- `evaluation_records`
  一条评估任务一条记录
- `evaluation_steps`
  一条 step trace 记录一行

##### `query.select`

必填，非空数组。

可以直接写字段名：

```json
["job_id", "episode", "step", "reward"]
```

也可以写对象：

```json
[
  {"expr": "metrics.win_rate", "alias": "win_rate"},
  {"agg": "avg", "expr": "metrics.win_rate", "alias": "avg_win_rate"}
]
```

##### 表达式规则

表达式使用点路径访问嵌套字段，例如：

- `metrics.win_rate`
- `metrics.success_rate`
- `paths.step_trace_path`
- `info.phase`
- `info.agent_observations.red_0`

当前不支持：

- `select: ["*"]`
- 任意 SQL
- 多表 join
- 子查询

##### `where` / `having` 操作符

当前支持：

- `=`
- `==`
- `!=`
- `>`
- `>=`
- `<`
- `<=`
- `in`
- `not_in`
- `contains`
- `startswith`
- `endswith`
- `is_null`
- `is_not_null`

##### 聚合函数

当前支持：

- `count`
- `sum`
- `avg`
- `min`
- `max`

##### `output`

支持键：

- `path`
  必填。本地路径或 `s3://bucket/key`
- `compression`
  可选。当前支持空值或 `gzip`

### 7.3 HTTP：step 数据导出示例

如果要导出 step 级数据，把：

- `query.from` 设为 `evaluation_steps`

并在 `select` 中直接读取 `info` 字段：

```json
{
  "query": {
    "from": "evaluation_steps",
    "select": [
      "job_id",
      "episode",
      "step",
      "reward",
      {"expr": "info.phase", "alias": "phase"},
      {"expr": "info.agent_observations.red_0", "alias": "red_0_obs"}
    ]
  }
}
```

这适合：

- 用 Pandas / Polars 离线分析
- 做 BI 或自定义报表
- 分析单步观测、奖励、动作和 hook 输出

### 7.4 CLI：导出 CSV

CLI 当前已经接入：

```bash
rayexp data export-csv <query_ref>
```

例如：

```bash
rayexp data export-csv examples/http_examples/data/export_evaluations_csv_minio.json
```

如果希望覆盖输出路径：

```bash
rayexp data export-csv \
  examples/http_examples/data/export_evaluations_csv_minio.json \
  --output /tmp/evaluation-summary.csv \
  --json
```

命令含义：

- `query_ref`
  指向一份 JSON 或 YAML 查询文件
- `--output`
  覆盖文件中 `output.path`
- `--json`
  以 JSON 方式打印返回结果

CLI 行为分两种：

- direct 模式
  CLI 在本地直接调用数据服务并写 CSV
- service 模式
  CLI 会把同一份查询请求转发到 HTTP `/data/evaluations/export/csv`

## 8. 一条真实的 HTTP 到 CLI 联动链路

这一节保留一条已经真实验证过的使用链路，用来说明：

- 本地 CLI
- 远程 HTTP 服务
- 远程 Ray 集群
- MinIO 产物
- 数据接口查询

### 7.1 本地 CLI 绑定到 242 HTTP 服务

样例 experiment：

- [eval_http_query_remote_minio_demo.yaml](../examples/stable_v2_demo/experiments/eval_http_query_remote_minio_demo.yaml)

接入命令：

```bash
rayexp --project-dir examples/stable_v2_demo \
  adopt \
  --mode service \
  --service-base-url http://192.168.99.242:18083 \
  --ray-address ray://192.168.99.242:10001 \
  --python-conda-env marl_ray_310 \
  --json
```

### 7.2 通过 CLI 提交评估

```bash
rayexp --project-dir examples/stable_v2_demo \
  run experiments/eval_http_query_remote_minio_demo.yaml --json
```

真实提交结果：

- `job_id = f1e98440d1f84a528d9fc31c11d233ef`
- `task = evaluate`
- `status = submitted`

### 7.3 用 HTTP 数据接口查询这条 CLI 提交的任务

列表查询：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/data/evaluations/query' \
  -H 'Content-Type: application/json' \
  -d '{
    "roots": ["s3://ht-artifacts/tutorial/rayexp_cli_http_eval_demo/jobs"],
    "storage": {
      "backend": "minio",
      "s3": {
        "endpoint_url": "http://192.168.99.242:9000",
        "access_key_id": "htminioadmin",
        "secret_access_key": "0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3",
        "region_name": "us-east-1",
        "addressing_style": "path",
        "verify_ssl": false
      }
    },
    "filters": {
      "tasks": ["evaluate"],
      "job_ids": ["f1e98440d1f84a528d9fc31c11d233ef"],
      "has_step_trace": true
    },
    "limit": 5
  }'
```

真实返回指标：

```json
{
  "job_id": "f1e98440d1f84a528d9fc31c11d233ef",
  "success_rate": 0.25,
  "win_rate": 0.25,
  "num_episodes": 8,
  "mean_episode_length": 20.25,
  "step_trace_records": 162
}
```

进一步查看详情和 step 数据：

```bash
curl -sS -X POST 'http://192.168.99.242:18083/data/evaluations/detail' \
  -H 'Content-Type: application/json' \
  -d '{
    "path": "s3://ht-artifacts/tutorial/rayexp_cli_http_eval_demo/jobs/f1e98440d1f84a528d9fc31c11d233ef/evaluate/artifact_index.json",
    "storage": {
      "backend": "minio",
      "s3": {
        "endpoint_url": "http://192.168.99.242:9000",
        "access_key_id": "htminioadmin",
        "secret_access_key": "0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3",
        "region_name": "us-east-1",
        "addressing_style": "path",
        "verify_ssl": false
      }
    },
    "step_trace": {
      "limit": 5
    }
  }'
```

## 9. 常见问题与边界

### 9.1 HTTP 会不会自动展开想定实验

不会。

当前纯执行类 HTTP JSON 不会自动把任意列表字段解释为 sweep。

### 9.2 如果必须通过 HTTP 做参数矩阵实验怎么办

当前推荐：

1. 用 CLI 的 `experiment.sweep` 展开
2. 让 CLI 以 `service` 模式经由 HTTP 提交

或者：

1. 调用方自己在客户端展开笛卡尔积
2. 再逐个调用 HTTP `/jobs/submit`

### 9.3 CLI 能不能完整替代所有数据接口

当前不能。

CLI 当前已经覆盖：

- `jobs status`
- `jobs result`
- `jobs step-trace`
- `data query`
- `data export-csv`

但仍有区别：

- HTTP 更适合前端、脚本和压缩传输
- CLI 更适合工作台内复用查询文件
- 对非常大的结果集，HTTP 仍更适合直接做接口层分页和流量控制

### 9.4 什么时候用 `/data/evaluations/detail`，什么时候用 step 下载

- 只看局部 step 预览，用 `/data/evaluations/detail`
- 要下载大量 step 数据或做离线分析，用 `/data/evaluations/step-trace/download`

### 9.5 查询和导出接口会不会重新跑评估

不会。

下面这些接口都是只读的：

- `/data/evaluations/query`
- `/data/evaluations/detail`
- `/data/evaluations/step-trace/download`
- `/data/evaluations/export/csv`

它们只读取已有 artifact，不会触发新的 Ray 任务。

### 9.6 当前已经真实验证通过的能力

1. `242` HTTP 服务向 `242` Ray 集群提交异步训练。
2. 训练模型、日志、评估结果可落到 `242` MinIO。
3. 可用训练得到的模型发起独立评估。
4. `/data/evaluations/query` 可以按 job、任务类型、是否有 step trace、数值阈值进行过滤。
5. `/data/evaluations/detail` 可以返回 artifact、评估摘要和 step 预览。
6. `/data/evaluations/export/csv` 可以把评估摘要或 step 数据直接导出为 CSV。
7. `/data/evaluations/step-trace/download` 可以下载压缩的原始 step trace。
8. `rayexp data query` 已可用同一份查询文件直接查询评估记录。
9. `240` 本地 CLI 可经 `242` HTTP 服务提交任务，随后由 `242` HTTP 数据接口查询结果。
