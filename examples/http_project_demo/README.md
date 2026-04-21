# HTTP Project Demo

这个目录是一个最小的 service-first rayexp 项目样例，对应：

```bash
rayexp init --name demo-http --profile http
```

它的目标不是复杂训练，而是给多用户 HTTP 服务场景提供一个最小、清晰、可直接复用的项目模板。

## 特点

- 项目配置默认是 `system.execution.mode=service`
- 默认 HTTP 服务地址是 `http://127.0.0.1:18083`
- 服务启动默认监听 `0.0.0.0`
- 远端 Ray 提交默认走 `Ray Jobs API`，不再依赖宿主机常驻 Ray Client
- 默认 `ui_schema` 模板会返回项目内当前可直接提交的卫星 `train_and_evaluate` 配置
- 同时保留轻量 `TinyCounterEnv`，方便最小 smoke 调试
- 模块化配置模板放在 `resources/default_config/`
- 项目根目录 `src/` 预留给自定义 Python 模块实现

## 远端 Ray 配置

当前这个 demo 目录默认按远端 Ray + Jobs API 使用，关键配置在：

```yaml
system:
  ray:
    mode: remote
    address: ray://192.168.99.242:10001
    jobs_api_py_executable: /opt/python31019/bin/python3.10
```

说明：

- `address` 是远端 Ray Client 地址
- `jobs_api_py_executable` 是远端 Ray head / driver 容器里实际存在的 Python 解释器
- 如果远端解释器路径不对，任务通常会在提交后很快失败
- 如果任务是“提交成功但远端 driver 很快报找不到配置 JSON”，优先看这份排障说明：
  [docs/ray_jobs_api_submit_payload_packaging_20260415.md](/workspace/HT-EXP/docs/ray_jobs_api_submit_payload_packaging_20260415.md)

如果你修改了 `.rayexp/project.yaml` 里的 `system.ray` 或 `system.python` 配置，记得重启一次 service，让 HTTP 进程刷新内部缓存：

```bash
PYTHONPATH=/workspace/RayRL_2/HT-EXP python -m src.cli.app --project-dir examples/http_project_demo service restart --json
```

## 启动服务

在仓库根目录执行：

```bash
PYTHONPATH=/workspace/RayRL_2/HT-EXP python -m src.cli.app --project-dir examples/http_project_demo service start --json
PYTHONPATH=/workspace/RayRL_2/HT-EXP python -m src.cli.app --project-dir examples/http_project_demo service health --json
```

如果已经安装了 `rayexp` 命令入口，也可以直接写：

```bash
rayexp --project-dir examples/http_project_demo service start --json
rayexp --project-dir examples/http_project_demo service health --json
```

## 提交实验

### CLI 方式

```bash
PYTHONPATH=/workspace/RayRL_2/HT-EXP python -m src.cli.app --project-dir examples/http_project_demo run experiments/train_tiny_http.yaml --json
```

这里虽然命令入口是 CLI，但在这个项目里它会按 `service` 模式通过 HTTP 服务提交，不会直接走本地 direct 执行。

### HTTP 方式

```bash
curl -sS -X POST http://127.0.0.1:18083/experiments/submit \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/RayRL_2/HT-EXP/examples/http_project_demo",
    "experiment_ref": "experiments/train_tiny_http.yaml"
  }'
```

### Plan 方式

CLI:

```bash
PYTHONPATH=/workspace/RayRL_2/HT-EXP python -m src.cli.app --project-dir examples/http_project_demo plan run plans/demo.yaml --json
```

如果计划声明了 `plan.inputs`，也可以直接从 CLI 覆盖：

```bash
PYTHONPATH=/workspace/RayRL_2/HT-EXP python -m src.cli.app \
  --project-dir examples/http_project_demo \
  plan run plans/demo.yaml \
  --input baseline_total_timesteps=2048 \
  --json
```

HTTP:

```bash
curl -sS -X POST http://127.0.0.1:18083/plans/run \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/RayRL_2/HT-EXP/examples/http_project_demo",
    "plan_ref": "plans/demo.yaml",
    "inputs": {
      "baseline_total_timesteps": 2048
    }
  }'
```

查询：

```bash
curl -sS "http://127.0.0.1:18083/plans/<plan_run_id>?project_dir=/workspace/RayRL_2/HT-EXP/examples/http_project_demo"
curl -sS "http://127.0.0.1:18083/plans/<plan_run_id>/result?project_dir=/workspace/RayRL_2/HT-EXP/examples/http_project_demo"
curl -sS "http://127.0.0.1:18083/plans/<plan_run_id>/logs?project_dir=/workspace/RayRL_2/HT-EXP/examples/http_project_demo&tail=100"
```

`plan_ref` 和 step 里的 `experiment_ref` 都支持本地路径、HTTP URL 和 `s3://` 远程配置引用。

### 自定义项目函数调用

HTTP 服务现在也支持调用项目内的自定义函数：

```bash
curl -sS -X POST http://127.0.0.1:18083/functions/call \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/HT-EXP/examples/http_project_demo",
    "module": "demo_ext.project_functions",
    "class": "build_demo_payload",
    "kwargs": {
      "project": "http_project_demo",
      "score": 0.625,
      "tags": ["satellite", "demo"]
    }
  }'
```

样例函数文件：

- `src/demo_ext/project_functions.py`

当前样例函数 `build_demo_payload` 实际返回结果：

```json
{
  "project": "http_project_demo",
  "score": 0.625,
  "tags": ["satellite", "demo"],
  "tag_count": 2,
  "summary": "http_project_demo:0.62"
}
```

请求字段说明：

- `module`
  Python 模块路径，例如 `demo_ext.project_functions`
- `class` / `name` / `method`
  三者任选一个，实际都表示要调用的函数名
- `kwargs`
  传给目标函数的关键字参数

## 目录说明

- `.rayexp/project.yaml`
  当前项目的系统配置
- `resources/default_config/`
  CLI 新项目默认生成的模板配置目录
- `src/`
  项目级基础模块目录，适合放自定义环境、wrapper、蓝方策略实现
- `experiments/train_tiny_http.yaml`
  一个最小训练实验
- `experiments/train_eval_satellite_http_quick_smoke.yaml`
  一个项目内卫星训练评估样例，和默认 `ui_schema` 模板保持一致
- `plans/demo.yaml`
  一个最小 plan 样例，用来验证 `/plans/*` 和 `rayexp plan ...` 链路
- `src/demo_ext/project_functions.py`
  一个项目级自定义函数样例，用来验证 `/functions/call`

## UI Schema 默认模板

当你调用：

```bash
curl -sS -X POST http://127.0.0.1:18083/config/templates/ui-schema \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/RayRL_2/HT-EXP/examples/http_project_demo"
  }'
```

服务会优先读取这个项目自己的：

```text
resources/http_templates/modules/
```

当前默认模板是：

- `resources/http_templates/modules/job/satellite_train_eval_http_quick_smoke.yaml`

当前项目内还补充了卫星专项模板族：

- `job/`
  覆盖 `train`、`train_and_evaluate`、`evaluate`
- `training/`
  覆盖 quick smoke PPO、noise smoke PPO、step-trace PPO、sensor-only sparse LSTM PPO、sensor-only curiosity LSTM PPO
- `environment/`
  覆盖 hybrid quick smoke、sensor-only sparse、student-t noise、gaussian multiplicative noise、curriculum stage1、curriculum stage2、step trace、fixed capture eval、reward-study capture/guidance/sparse
- `simulation/`
  覆盖 quick smoke、sensor-only sparse、noise short-horizon、gaussian multiplicative noise eval、curriculum、step trace、fixed capture eval、reward-study capture/guidance/sparse
- `blue_policy/`
  覆盖 greedy、hold、random、tangential、velocity-aware、distance-switch、greedy+tangential mixture、zigzag
- `task/`
  覆盖当前卫星捕获评估任务

它的特点：

- 返回的是这个项目本地可直接提交的原始 job 配置，不是全局公共模板
- 默认蓝方策略来自 `src/demo_ext/blue_policies.py`
- 默认实验配置来自 `resources/default_config/` 下迁入的卫星 quick smoke 配置
- 如果请求里带了 `project_dir`，服务会自动补上 `runtime_extensions.workspaces`，保证 `demo_ext.*` 可以被远端/本地 Ray job 导入
- 如果请求里带了 `project_dir`，`/config/templates/ui-schema` 默认返回的 `form` 就会把项目内的 `simulation_ref` 等引用展开
- 对环境相关配置，默认还会优先做扁平化，不再强制把 `simulation` 单独拆成一个子块
- 如果前端确实想保留 `simulation` 分层，可以显式传 `preserve_environment_sections=true`
- 同时也会返回 `raw_form`，保留模板原始写法，方便调试对照

### `form` 实际样例

实际请求：

```bash
curl -sS -X POST http://127.0.0.1:56589/config/templates/ui-schema \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/HT-EXP/examples/http_project_demo",
    "template_name": "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise"
  }'
```

实际返回关键片段：

```json
{
  "selection": {
    "resolved": true,
    "selected_template": {
      "name": "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise"
    }
  },
  "form": {
    "defaults": {
      "simulation_ref": "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation",
      "simulation": {
        "observation_mode": "sensor_only",
        "max_episode_steps": 8,
        "random_blue_distance_range": [950.0, 1100.0]
      }
    }
  },
  "raw_form": {
    "defaults": {
      "simulation_ref": "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation"
    }
  },
  "form_error": null
}
```

这里最重要的区别是：

- `form.defaults` 已经补出 `simulation` 全量细节
- `raw_form.defaults` 只保留模板原始写法里的 `simulation_ref`
- 如果前端希望用户直接修改 `max_episode_steps`、`observation_mode` 这类 ref 内字段，默认直接使用 `form`

## 适用场景

- 单机把项目包装成 HTTP 服务
- 多用户共享同一套项目目录，通过 HTTP 提交实验
- 做项目化 HTTP 接口联调，而不是直接手写 raw JSON 配置
- 验证 `service` 与 CLI 是否共享同一套远端 Jobs 提交后端
