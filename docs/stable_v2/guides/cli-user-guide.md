# CLI 用户手册

本文档是 CLI 用户入口页，不涉及 HTTP 请求接口。

需要先说明当前推荐的项目入口分流：

- `rayexp init --profile cli`
  个人用户、本地命令行、日常开发默认选这个
  新项目默认就是 `direct + persistent_client + job_store index`
- `rayexp init --profile http`
  多用户 HTTP 服务项目，CLI 仍然可用，但项目默认以 `service` 模式工作

如果你的目标是“启动一个可供多人访问的 HTTP 服务”，不要再优先维护原始启动脚本，直接使用项目化 `service start` 和 `--profile http`。

建议按以下顺序阅读：

## 1. 第一次使用

先看：

- [`getting-started.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/guides/getting-started.md)

该文档适合第一次接触系统的用户，目标是尽快跑通一个最小样例。

如果你要看最小的 HTTP 项目样例，可以直接同时参考：

- [`../../../examples/http_project_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/http_project_demo/README.md)

在运行 CLI 之前，如果需要先补齐 Python 依赖，可以直接安装导出的 requirements 文件。

安装仓库根目录依赖：

```bash
pip install -r /workspace/RayRL_2/HT-EXP/requirements.txt
```

安装示例项目依赖：

```bash
pip install -r /workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/requirements.txt
```

如果当前使用指定 conda 环境，推荐显式在目标环境中执行：

```bash
conda run --no-capture-output -n marl_ray_310 \
  python -m pip install -r /workspace/RayRL_2/HT-EXP/requirements.txt
```

如果需要重新生成 requirements，而不是使用仓库中已有快照，可以执行：

```bash
rayexp project export-requirements --json
```

## 2. 理解项目与配置

再看：

- [`projects-and-configuration.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/guides/projects-and-configuration.md)

该文档说明：

- 项目目录如何组织
- 系统配置、模块配置、实验配置如何分层
- 为什么要把仿真环境和任务拆开

## 3. 提交和管理实验

接着看：

- [`running-experiments.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/guides/running-experiments.md)

该文档说明：

- 如何提交训练、评估和运行任务
- 如何查看任务状态、日志和结果
- 如何处理参数矩阵
- 如何管理 Ray 连接和本地常驻集群

## 4. 存储与产物

最后看：

- [`storage-and-artifacts.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/guides/storage-and-artifacts.md)

该文档说明：

- 本地 / 远端 / 双写三种 artifact 语义
- 本地资源目录如何组织
- 如何拉取和管理产物

另外建议配合查阅：

- [`../reference/cli_command_reference.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/reference/cli_command_reference.md)

该文档逐条列出当前所有 CLI 命令的用途、参数和示例。

## 5. CLI 用户需要理解的核心概念

CLI 用户只需要重点理解：

- 项目
- 配置
- 实验
- 任务
- 产物

其中最关键的变化有两个：

- 系统配置和实验配置要分开理解
- 仿真环境和任务要分开理解

## 6. 激活模式

CLI 支持两种接入方式：

- 一次性 shell 初始化
- 当前 shell 的临时激活

推荐先做一次性 shell 初始化。这样后续重新打开 Bash 或 Zsh 时，都可以直接使用 `rayexp`。

一次性初始化：

```bash
python -m src.cli.app self install --json
```

查看当前 shell 的接入状态：

```bash
python -m src.cli.app self doctor --json
```

卸载接入：

```bash
python -m src.cli.app self uninstall --json
```

如果只想看底层将要写入 rc 文件的 `source` 内容：

```bash
python -m src.cli.app shell-init --print-script --json
```

当前支持：

- Bash
- Zsh
- Fish

系统会根据当前 `SHELL` 自动识别，也可以手动指定：

```bash
python -m src.cli.app self install --shell zsh --json
```

临时激活的作用是进入一次后，当前 shell 内不需要反复输入 `python -m src.cli.app`。

`activate` 的作用不是“安装 CLI”，而是“为当前 shell 绑定默认项目”。

激活前：

- 是否能使用 `rayexp`，取决于是否已经执行过 `self install`
- 如果当前目录不在项目内，通常需要显式写 `--project-dir`
- 补全无法稳定知道应该从哪个项目的 `experiments/` 和 `resources/default_config/` 中给候选

激活后：

- 当前 shell 会记录 `RAYEXP_PROJECT_DIR`
- 提示符会显示当前项目
- `rayexp run experiments/train_demo.yaml` 这类相对路径命令会默认相对当前项目解析
- 补全会按当前项目提供实验和配置候选

因此，`self install` 解决的是“命令可不可用”，`activate` 解决的是“当前 shell 正在操作哪个项目”。

在当前 shell 中激活：

```bash
source scripts/rayexp-activate.sh <project_dir>
```

自动拉起交互式 shell：

```bash
python -m src.cli.app --project-dir <project_dir> activate
```

激活后会自动完成三件事：

- 把仓库内的 `scripts/` 加入 `PATH`
- 设置 `RAYEXP_PROJECT_DIR`
- 自动注册当前 shell 对应的补全
- 允许直接使用 `rayexp ...`

如果是 Fish，需要使用对应脚本：

```fish
source scripts/rayexp-activate.fish <project_dir>
```

例如：

```bash
rayexp status
rayexp config list
rayexp run experiments/train_demo.yaml
```

当前补全主要覆盖：

- 顶层命令和常用子命令
- `experiments/*.yaml` 实验文件
- `resources/default_config/**/*.yaml` 配置文件
- 常用选项如 `--json`、`--project-dir`

一次性 shell 初始化会按当前 shell 自动加载对应补全实现。
当前补全策略是：

- 顶层命令、子命令、常用选项使用 shell 内置的静态命令树完成
- 项目相关的实验文件、配置文件、查询文件、job id 使用轻量的本地扫描完成

这样做的目标是避免按一次 `Tab` 就启动一次 Python 解释器，降低激活后的交互延迟。

对于旧项目，如果仍然使用历史 `configs/` 布局，CLI 也会继续兼容读取；但新建项目默认使用 `resources/default_config/`。

## 7. Ray 连接与本地常驻集群

CLI 与 HTTP 入口共享同一套任务后端，差别只在入口形式：

- CLI `direct` 模式：CLI 直接调用本地 Python 服务层，再连接 Ray
- CLI `service` 模式：CLI 调用 HTTP 服务，由 HTTP 服务再连接 Ray
- HTTP 服务：HTTP 请求进入服务端，再复用相同执行后端提交到 Ray

因此，CLI 和 HTTP 不是两套执行系统，而是两种入口。

推荐理解成两种项目形态：

- `profile=cli`
  默认给个人 CLI 用户，通常从 `direct` 模式起步，并默认开启 `persistent_client + 本地持久 service 自动拉起 + job_store index`
- `profile=http`
  默认给多用户共享服务，通常从 `service` 模式起步

如果你希望把当前项目作为 HTTP 服务启动，推荐直接：

```bash
rayexp init --name demo-http --profile http
rayexp service start --json
```

如果要把已有目录收敛成这类项目，使用：

```bash
rayexp adopt --name existing-http-project --profile http
```

这套路径的目标是让 CLI 和 HTTP 继续共用同一套底层执行服务，而不是再维护一套独立的原始 HTTP 启动脚本。

当前推荐用下面几个命令显式管理 Ray：

查看当前项目的 Ray 状态：

```bash
rayexp ray status --json
```

连接远程 Ray 集群并写入当前项目配置：

```bash
rayexp ray connect --address ray://192.168.99.242:10001 --json
```

启动本地常驻 Ray 集群并写入当前项目配置：

```bash
rayexp ray start-local --json
```

说明：

- `start-local` 会使用当前 CLI 所在的 Python 环境启动 Ray，避免 CLI 和本地常驻 Ray 进程来自不同 conda 环境
- 默认 `--host auto`，会自动探测当前环境中可用的本机地址
- 启动成功后会返回可实际连接的地址，以及后台日志文件位置
- 启动后会异步提交一个 warmup 进程，尽量把首次任务提交前的后端初始化提前完成

如果希望显式阻塞等待预热完成，可以手动执行：

```bash
rayexp ray warmup --json
```

停止本地常驻 Ray 集群：

```bash
rayexp ray stop-local --json
```

如果项目内代码、脚本、共享库或其它运行时资源已经更新，但本地常驻 Ray 仍然返回旧行为，可以执行：

```bash
rayexp project reload-runtime --json
```

这个命令会清理项目运行态缓存；在本地常驻 Ray 模式下，还会自动执行一次 `stop-local -> start-local -> warmup`。

如果 `system.ray.mode=remote` 但 `system.ray.address` 为空，CLI 会提示当前会退回到临时本地 Ray。

这种模式仍然有价值：

- 没有远程集群时可以本地测试
- 远程集群不可用时仍可做最小验证

但需要注意，这种临时本地 Ray 是进程级的，不适合跨多次 CLI 调用做稳定任务管理。需要持久化任务状态时，应使用远程集群或 `rayexp ray start-local` 启动本地常驻集群。

为了降低误导性，CLI 在这种回退模式下会把最近一次提交写入项目的 `.rayexp/runtime/ephemeral_jobs.json`。因此后续执行 `rayexp jobs list` 或 `rayexp jobs status <job_id>` 时，至少还能看到一个本地占位状态，通常是 `submitted`，并且会明确提示这不是实时持久任务状态。

如果项目依赖固定 Python 环境，例如某些包只安装在 `marl_ray_310`，建议在 `.rayexp/project.yaml` 里声明：

```yaml
system:
  python:
    conda_env: marl_ray_310
```

此后即使当前 shell 还停留在 `base`，`rayexp` 也会在执行 `ray start-local`、`run` 等项目命令前自动重进到项目指定环境。

## 8. 输出与调试模式

CLI 默认会尽量屏蔽内部噪声输出，例如：

- Ray 初始化日志
- 执行链路中的标准输出和标准错误
- 训练提交过程中的非结果性打印

默认行为是只输出命令结果本身。

对于 `run` 这类提交命令，默认只输出摘要和 `job_id`，避免把完整配置直接刷满终端。
如果需要完整提交配置，请显式使用 `--json`。

如果需要排查问题，可以加全局参数：

```bash
rayexp --debug run experiments/train_demo.yaml
```

## 9. 当前已实现命令

项目命令：

- `rayexp init`
- `rayexp adopt`
- `rayexp status`
- `rayexp inspect`
- `rayexp doctor`
- `rayexp project reload-runtime`

配置命令：

- `rayexp config list`
- `rayexp config show`
- `rayexp config validate`
- `rayexp config render`

实验命令：

- `rayexp experiment list`
- `rayexp experiment describe`
- `rayexp experiment clone`

运行命令：

- `rayexp run`

Ray 管理命令：

- `rayexp ray status`
- `rayexp ray connect`
- `rayexp ray disconnect`
- `rayexp ray warmup`
- `rayexp ray start-local`
- `rayexp ray stop-local`

任务命令：

- `rayexp jobs list`
- `rayexp jobs status`
- `rayexp jobs logs`
- `rayexp jobs result`
- `rayexp jobs step-trace`
- `rayexp jobs cancel`

数据命令：

- `rayexp data query`
- `rayexp data export-csv`

TensorBoard 命令：

- `rayexp tensorboard start`
- `rayexp tensorboard status`
- `rayexp tensorboard stop`

产物命令：

- `rayexp artifacts list`
- `rayexp artifacts pull`

## 10. 后续阶段命令

下面这些还属于后续阶段设计，当前未实现：

- `rayexp config edit`
- `rayexp jobs resume`
- `rayexp jobs interrupt`
- `rayexp storage status`
- `rayexp storage sync`

## 11. 推荐命令视图

项目命令：

- `rayexp init`
- `rayexp adopt`
- `rayexp status`
- `rayexp inspect`
- `rayexp project reload-runtime`

配置命令：

- `rayexp config list`
- `rayexp config show`
- `rayexp config validate`
- `rayexp config render`

运行命令：

- `rayexp run`

Ray 管理命令：

- `rayexp ray status`
- `rayexp ray connect`
- `rayexp ray warmup`
- `rayexp ray start-local`
- `rayexp ray stop-local`

任务命令：

- `rayexp jobs list`
- `rayexp jobs status`
- `rayexp jobs logs`
- `rayexp jobs result`
- `rayexp jobs step-trace`
- `rayexp jobs cancel`

数据命令：

- `rayexp data query`
- `rayexp data export-csv`

TensorBoard 命令：

- `rayexp tensorboard start`
- `rayexp tensorboard status`
- `rayexp tensorboard stop`

产物命令：

- `rayexp artifacts list`
- `rayexp artifacts pull`
