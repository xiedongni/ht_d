# 快速开始

本教程采用“先跑通一个最小样例，再逐步理解结构”的方式编写。

本文以当前已经落地的 CLI `rayexp` 为例，目标是在最短路径内完成以下事情：

1. 初始化一个项目
2. 创建一个最小训练实验
3. 校验并渲染配置
4. 提交训练
5. 查询结果并拉取产物

需要先明确一个边界：

- 当前主入口是 `rayexp` 和 `python -m src.cli.app`
- 当前主配置模型是项目目录下的 `.rayexp/ + resources/default_config/ + experiments/`
- 仓库根目录 `configs/` 和 `src/entry.py` 属于旧入口链路，不是这里的主流程
- 当前推荐只保留两条主使用路径：
  - 个人用户：`rayexp init --profile cli`
  - 多用户 HTTP 服务：`rayexp init --profile http`
- 原始的手写 HTTP 启动脚本不再是推荐主流程，优先使用项目化 `service start`

## 1. 前置准备

开始前需要准备：

- 一个本地工作目录
- 已安装的 Python 环境
- 可访问的 Ray 运行环境

首次使用时，建议先做一次 shell 初始化：

```bash
python -m src.cli.app self install --json
```

这一步会自动识别当前 shell，并把 `rayexp` 命令和补全注册到对应的 rc 文件中。

当前支持：

- Bash
- Zsh
- Fish

## 2. 直接跑通现成样例

仓库中已经提供了一个真实可运行的样例项目：

- [`examples/stable_v2_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/README.md)
- [`examples/http_project_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/http_project_demo/README.md)

完成一次性 shell 初始化后，新开一个终端即可直接使用 `rayexp`。

如果当前终端还没有重新打开，也可以临时进入激活模式。这样后续都可以像普通命令行工具一样直接输入 `rayexp ...`。

在仓库根目录执行：

```bash
source scripts/rayexp-activate.sh examples/stable_v2_demo
```

如果希望自动拉起一个交互式 shell，也可以执行：

```bash
python -m src.cli.app --project-dir examples/stable_v2_demo activate
```

进入激活模式后执行：

```bash
rayexp inspect --json
rayexp doctor --json
rayexp config render experiments/train_demo.yaml
rayexp run experiments/train_demo.yaml
rayexp run experiments/train_eval_demo.yaml
```

这个样例会真实演示：

- 项目内自定义 Python 包 `src/demo_ext`
- 第三方 Python 库 `numpy` 和 `yaml`
- `resources/data` 下的数据文件
- `resources/bin` 下的脚本资源
- 训练完成后的模型、日志和 `artifact_index.json`
- `run experiments/train_eval_demo.yaml` 完成后的 `evaluation_results.json`
- 结果与 artifact index 中基于项目根目录的相对路径记录

## 3. 创建新项目

进入一个空目录后执行：

```bash
rayexp init --name demo-project
```

这条命令默认等价于：

```bash
rayexp init --name demo-project --profile cli
```

默认会同时写入：

- `system.execution.mode=direct`
- `system.execution.direct.persistent_client=true`
- `system.execution.daemon.enabled=true`
- `system.execution.daemon.auto_start=true`
- `system.job_store.root_dir=./artifacts/job_store`
- `system.job_store.index.root_dir=./artifacts/job_store/index`

补充说明：

- `system.execution.daemon.*` 现在仍然保留，但它描述的是 direct 模式下本地持久 service 的兼容配置
- 用户侧不再使用单独的 `daemon` CLI 命令，统一改为 `service`

适用场景：

- 单人本地 CLI 使用
- 本地调试
- 直接连接本地或远程 Ray

如果你要创建一个“以 HTTP 服务为主”的项目，推荐直接执行：

```bash
rayexp init --name demo-http --profile http
```

这个 profile 会默认写入：

- `system.execution.mode=service`
- `system.execution.service.base_url=http://127.0.0.1:18083`
- service 启动默认监听 `0.0.0.0`

适用场景：

- 多用户共享一个项目目录
- 本地启动 HTTP 服务，再由前端或脚本访问
- 统一使用项目实验文件，而不是继续维护原始 raw JSON / 原始启动脚本

如果是已有目录，也可以使用：

```bash
rayexp adopt --name existing-project --profile cli
rayexp adopt --name existing-http-project --profile http
```

完成后，项目目录应类似：

```text
demo/
  .rayexp/
    project.yaml
  src/
  resources/
    default_config/
      environments/
      tasks/
      algorithms/
      storages/
  experiments/
  outputs/
  artifacts/
```

说明：

- `resources/default_config/` 是 CLI 新项目的默认模板配置目录
- 运行时优先读取这里的模块配置
- 项目根目录保留 `src/`，用于放自定义环境、wrapper、蓝方策略等基础 Python 模块实现

如果你只是想先看一个最小的 HTTP 项目长什么样，可以直接参考：

- [`examples/http_project_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/http_project_demo/README.md)

## 4. 创建第一个实验

建议至少准备三个模块：

- 一个环境入口
- 一个任务
- 一个算法

如果环境依赖单独的底层仿真，再额外准备一个 `simulation` 模块，并在环境配置里通过 `simulation_ref` 引用它。

然后在 `experiments/train_demo.yaml` 中组合它们。

最小实验应只表达：

- 这是训练任务
- 使用哪个环境
- 使用哪个任务
- 使用哪个算法

## 5. 先校验，再渲染

提交前建议先执行：

```bash
rayexp config validate experiments/train_demo.yaml
rayexp config render experiments/train_demo.yaml
```

这一步的意义是：

- 确认模块引用正确
- 确认覆盖项生效
- 确认环境、可选仿真和任务已正确装配
- 确认运行时资源和 artifact 策略符合预期

## 6. 提交训练

```bash
rayexp run experiments/train_demo.yaml
```

系统应自动完成：

- 识别项目根目录
- 收集本地源码和资源目录
- 生成运行时 bundle 计划
- 提交任务并返回 `job_id`

## 7. 查看任务

任务提交后，建议按下面顺序查看：

```bash
rayexp jobs status <job_id>
rayexp jobs logs <job_id> --json
rayexp jobs result <job_id> --json
```

如果你希望换一个终端或换一个 CLI 进程后仍然能继续查询同一个 job，建议在项目的 `.rayexp/project.yaml` 中保留：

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

这样 manager actor 被刷新后，查询会优先从持久化索引恢复，而不是只依赖旧内存。

## 8. 拉取产物

如果任务已完成，可拉取产物：

```bash
rayexp artifacts list <job_id> --json
rayexp artifacts pull <job_id> --json
```

常见产物包括：

- 模型文件
- 日志
- 评估结果
- artifact 索引

## 9. 下一步

跑通最小样例后，建议继续阅读：

- 项目与配置：[`projects-and-configuration.md`](/workspace/RayRL_2/HT-EXP/docs/guides/projects-and-configuration.md)
- 运行实验：[`running-experiments.md`](/workspace/RayRL_2/HT-EXP/docs/guides/running-experiments.md)
- 存储与产物：[`storage-and-artifacts.md`](/workspace/RayRL_2/HT-EXP/docs/guides/storage-and-artifacts.md)
- HTTP 服务项目：[`../http_api_guide.md`](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)
