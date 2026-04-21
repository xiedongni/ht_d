# HT-EXP

面向 Ray/RLlib 的强化学习实验与服务化框架，当前重点包含三部分能力：

- 可配置的训练、评估、推理执行链路
- 面向前端动态表单的模块化配置模板系统
- 基于 FastAPI 的任务服务、文件服务对接与任务生命周期管理
- 面向项目工作台和 `rayexp` CLI 的实验管理能力

## 快速入口

- 文档总目录：[`docs/README.md`](/workspace/RayRL_2/HT-EXP/docs/README.md)
- HTTP 接口：[`docs/http_api_guide.md`](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)
- JSON 参数说明：[`docs/json_config_reference.md`](/workspace/RayRL_2/HT-EXP/docs/json_config_reference.md)
- 配置模板与前端动态表单：[`docs/config_template_guide.md`](/workspace/RayRL_2/HT-EXP/docs/config_template_guide.md)
- 计算图实现与编写：[`docs/compute_graph_implementation.md`](/workspace/RayRL_2/HT-EXP/docs/compute_graph_implementation.md)、[`docs/compute_graph_user_manual.md`](/workspace/RayRL_2/HT-EXP/docs/compute_graph_user_manual.md)
- 仿真组件与环境解耦：[`docs/simulation_components_guide.md`](/workspace/RayRL_2/HT-EXP/docs/simulation_components_guide.md)
- 示例脚本：[`examples/README.md`](/workspace/RayRL_2/HT-EXP/examples/README.md)

## 环境

推荐使用现有 conda 环境：

```bash
conda activate marl_ray_310
```

常见启动方式：

```bash
python -m src.cli.app --project-dir examples/stable_v2_demo inspect --json
python -m src.cli.app --project-dir examples/stable_v2_demo service start --port 18083 --json
python -m src.cli.app --project-dir examples/stable_v2_demo run experiments/train_demo.yaml --json
scripts/run-test-suite
```

推荐的日常使用入口：

- `rayexp service ...`
  管理 HTTP 服务进程，替代旧的 `scripts/http_service_ctl.sh`
- `rayexp ray ...`
  管理本地持久 Ray 或连接远程 Ray 集群
- `rayexp run ...`
  提交单个实验
- `rayexp jobs ...`
  查询状态、结果、日志和 step trace

如果当前 shell 已激活样例项目：

```bash
source scripts/rayexp-activate.sh examples/stable_v2_demo
rayexp service start --port 18083 --json
rayexp run experiments/train_demo.yaml --json
```

## 目录说明

```text
configs/   遗留根级配置模板，仅供旧入口链路参考
docs/      使用文档、接口文档、配置说明
dockers/   文件服务容器与部署脚本
examples/  示例与历史演示脚本
scripts/   服务管理与示例脚本
src/       框架源码
tests/     自动化测试与手工测试
```

当前推荐优先阅读：

- [`docs/README.md`](/workspace/RayRL_2/HT-EXP/docs/README.md)
- [`examples/stable_v2_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/README.md)

## 测试

自动化测试按职责拆分在 `tests/` 下：

- `tests/test_http_service.py`
  HTTP 服务与任务接口
- `tests/test_http_json_cases.py`
  基于 JSON case 的端到端接口测试
- `tests/test_http_storage_workflow.py`
  HTTP 文件服务存储链路
- `tests/test_satellite_storage_workflow.py`
  多星环境训练/评估与存储链路
- `tests/test_satellite_smoke.py`
  卫星环境 smoke 测试
- `tests/rayexp/`
  当前项目工作台 / `rayexp` CLI / 服务层的主测试集，后续会继续向顶层命名迁移

如果只想看 JSON 接口测试格式，先看 [`tests/http_cases/README.md`](/workspace/RayRL_2/HT-EXP/tests/http_cases/README.md)。

当前默认测试约定：

- HTTP 相关测试默认启动本地 HTTP 服务，不默认连接 `192.168.99.242:18083`
- 如果需要验证远程 Ray 集群，显式设置 `RAYEXP_REMOTE_RAY_ADDRESS=ray://192.168.99.242:10001`
- 推荐链路是“本地 HTTP 服务 + 远程 Ray 集群”，把代码验证和远端部署版本问题拆开
- 默认一键测试入口是 `scripts/run-test-suite`
- 该入口会按测试文件逐个起独立 `pytest` 子进程，单个文件失败不会中断整轮，并把日志写到 `artifacts/test_runs/<timestamp>/`
- 如果只想定向跑某几个文件，使用 `scripts/run-test-suite --file tests/test_http_service.py --file tests/test_ray_jobs_api_client.py`
- `tests/manual/` 是手工验证脚本，不属于默认自动化套件；`others/*/tests` 也不在默认 `pytest` 收集范围内

## 当前入口与遗留入口

- 当前主入口是 `rayexp`、`python -m src.cli.app` 和 HTTP 服务 [`src/http_service.py`](/workspace/RayRL_2/HT-EXP/src/http_service.py)
- 当前主配置模型是“项目目录 `.rayexp/ + configs/ + experiments/`”
- 仓库根目录 [`configs/README.md`](/workspace/RayRL_2/HT-EXP/configs/README.md) 所描述的 `configs/` 仅保留为旧入口链路参考
- `src/entry.py` / `src.entry_service` 仍在仓库中，主要用于兼容旧测试和旧链路，不再作为推荐日常入口
- 根目录的兼容导出模块如 `src/compute_graph.py`、`src/ob_gym_multi.py` 仍然保留，因为旧配置、旧测试和部分环境实现仍在引用。
- 运行产物建议落在 `outputs/`、`logs/`、`checkpoints/`、`tensorboard/` 等目录，这些目录现在也加入了忽略规则，避免再次混入仓库。
