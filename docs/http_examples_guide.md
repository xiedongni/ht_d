# HTTP 示例与数据查询手册

本文档专门说明仓库中的 HTTP 请求样例目录、使用方式、可查询字段、执行边界和底层实现原则。

样例目录位置：

- [examples/http_examples](/workspace/RayRL_2/HT-EXP/examples/http_examples)

如果要看完整接口定义，继续参考：

- [http_api_guide.md](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)

如果要看一次真实的 242 集群训练、评估和数据查询实操，继续参考：

- [http_satellite_training_evaluation_data_tutorial.md](/workspace/RayRL_2/HT-EXP/docs/http_satellite_training_evaluation_data_tutorial.md)

## 压缩传输说明

当前 HTTP 服务支持的是响应压缩。

推荐规则：

- 大多数 JSON 查询请求统一使用 `curl --compressed`
- 或显式加 `-H 'Accept-Encoding: gzip'`
- 不要把请求体 JSON 自己压成 gzip 再发

原因：

- 服务端对大多数非流式 JSON 响应启用了全局 gzip 响应压缩
- `step-trace/download` 这类流式下载接口则由接口自身控制压缩格式

推荐写法：

```bash
curl --compressed -sS -X POST 'http://127.0.0.1:18083/data/evaluations/query' \
  -H 'Content-Type: application/json' \
  -H 'Accept-Encoding: gzip' \
  --data @examples/http_examples/data/query_evaluations_minio.json
```

边界说明：

- 小响应体可能不会压缩，因为服务端有最小压缩阈值
- 流式下载接口的压缩以接口返回格式为准

## 1. 目录组织

样例按两类分开：

- `requests/`
  执行类请求，会触发训练、评估、运行或 train-and-evaluate。
- `data/`
  数据类请求，只查询已有 artifact，不会触发 Ray 任务。

子目录约定：

- `requests/tutorial`
  文档中直接引用的推荐样例。
- `requests/demo`
  面向仓库内演示环境和项目化 demo 工作台的样例。
- `requests/satellite_1v1`
  历史 1v1 卫星实验请求，结构仍兼容，但很多文件带现场地址、模型路径和存储前缀，使用前要替换。

## 2. 执行类样例怎么用

### 2.1 基本用法

执行类样例可以直接发给 HTTP 服务：

```bash
curl -sS -X POST 'http://127.0.0.1:18083/train/async' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/requests/tutorial/http_tutorial_quick_minio_train.json
```

或：

```bash
curl -sS -X POST 'http://127.0.0.1:18083/evaluate' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/requests/tutorial/http_tutorial_quick_minio_evaluate.json
```

如果你要在评估阶段给训练智能体观测加入高斯乘法噪声，可以直接用：

```bash
curl -sS -X POST 'http://127.0.0.1:18083/evaluate' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/requests/tutorial/http_evaluate_satellite_gaussian_multiplicative_noise.json
```

这个样例的关键点是：

- `task = evaluate`
- `environment.wrappers[0] = ObservationNoiseWrapper`
- `distribution = gaussian`
- `mode = multiplicative`
- `model_path` 需要替换成真实可访问模型路径

### 2.2 支持的包裹方式

服务端当前支持两种提交格式：

1. 顶层直接就是运行配置
2. 用 `{"config": {...}}` 包一层

两者在执行语义上等价。

### 2.3 当前推荐的配置写法

当前推荐优先使用环境入口和底层仿真分离的形式：

```json
{
  "config": {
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

推荐原因：

- `environment` 负责环境入口和适配层
- `simulation` 负责底层仿真、卫星、推进器、传感器、轨道等参数
- 更符合当前项目里“环境壳 + 仿真后端”的拆分方向

兼容性说明：

- 历史扁平 `environment` 写法仍兼容
- 服务端在执行前会做必要桥接
- 但新的样例和文档不再继续扩散扁平写法

## 3. 数据类样例怎么用

数据类样例对应四个常用接口：

- `POST /data/evaluations/query`
- `POST /data/evaluations/detail`
- `POST /data/evaluations/step-trace/download`
- `POST /data/evaluations/export/csv`

### 3.1 评估列表查询

示例文件：

- [query_evaluations_minio.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/data/query_evaluations_minio.json)

调用方式：

```bash
curl --compressed -sS -X POST 'http://127.0.0.1:18083/data/evaluations/query' \
  -H 'Content-Type: application/json' \
  -H 'Accept-Encoding: gzip' \
  --data @examples/http_examples/data/query_evaluations_minio.json
```

### 3.2 评估详情与 step 预览

示例文件：

- [detail_evaluation_minio.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/data/detail_evaluation_minio.json)

调用方式：

```bash
curl -sS -X POST 'http://127.0.0.1:18083/data/evaluations/detail' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/data/detail_evaluation_minio.json
```

### 3.3 下载 step trace 原始文件

示例文件：

- [download_step_trace_minio.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/data/download_step_trace_minio.json)

调用方式：

```bash
curl -sS -X POST 'http://127.0.0.1:18083/data/evaluations/step-trace/download' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/data/download_step_trace_minio.json \
  -o evaluation_steps.jsonl.gz
```

### 3.4 导出 CSV

示例文件：

- [export_evaluations_csv_minio.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/data/export_evaluations_csv_minio.json)

调用方式：

```bash
curl -sS -X POST 'http://127.0.0.1:18083/data/evaluations/export/csv' \
  -H 'Content-Type: application/json' \
  --data @examples/http_examples/data/export_evaluations_csv_minio.json
```

## 4. `POST /data/evaluations/query` 支持哪些查询键

### 4.1 顶层键

- `roots`
  必填。评估数据根路径列表。
- `storage`
  当 `roots` 里包含 `s3://...` 时必填。
- `filters`
  可选。筛选条件对象。
- `recursive`
  可选。默认 `true`。
- `sort_by`
  可选。结果排序字段。
- `sort_order`
  可选。`asc` 或 `desc`。
- `offset`
  可选。分页起点。
- `limit`
  可选。分页大小。
- `group_by`
  可选。当前主要用于按 `job_id` 聚合。
- `include_artifact_index`
  可选。是否把完整 `artifact_index` 放回结果。
- `include_evaluation_results`
  可选。是否把完整 `evaluation_results` 放回结果。

### 4.2 `filters` 支持键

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

### 4.3 `sort_by` 支持键

- `created_at`
- `job_id`
- `task`
- `win_rate`
- `success_rate`
- `mean_reward`
- `mean_episode_length`
- `num_episodes`

## 5. `POST /data/evaluations/export/csv` 支持哪些查询键

这个接口不接受自由 SQL 字符串，而是接受结构化查询对象。

### 5.1 顶层键

- `roots`
- `storage`
- `filters`
- `recursive`
- `query`
- `output`

### 5.2 `query` 支持键

- `from`
  必填。当前支持：
  - `evaluation_records`
  - `evaluation_steps`
- `select`
  必填。非空数组。
- `where`
  可选。行级过滤。
- `group_by`
  可选。分组字段数组。
- `having`
  可选。聚合后过滤。
- `order_by`
  可选。排序规则数组。
- `offset`
  可选。
- `limit`
  可选。

### 5.3 `select` 的写法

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

### 5.4 支持的表达式

表达式使用点号访问嵌套字段，例如：

- `metrics.win_rate`
- `metrics.success_rate`
- `paths.step_trace_path`
- `info.phase`
- `info.agent_observations.red_0`

当前不支持：

- `select: ["*"]`
- 任意 SQL 函数
- 多数据集 join
- 子查询

### 5.5 `where` / `having` 支持的操作符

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

### 5.6 支持的聚合函数

- `count`
- `sum`
- `avg`
- `min`
- `max`

### 5.7 `output` 支持键

- `path`
  必填。本地路径或 `s3://bucket/key`
- `compression`
  可选。当前支持空值或 `gzip`

## 6. 底层原理

### 6.1 评估数据是怎么被发现的

数据接口不会直接查询 Ray 任务运行态，而是扫描已有 artifact：

1. 遍历 `roots`
2. 识别任务目录、`artifact_index.json` 或 `evaluation_results.json`
3. 优先以 `artifact_index.json` 作为主索引
4. 组装统一的记录摘要
5. 如有需要，再继续读取 `evaluation_results.json` 或 `evaluation_steps.jsonl`

这意味着：

- 任务结束后，即使 job manager 里已经没有这个任务，只要 artifact 还在，数据接口仍可查询
- 这套机制同时兼容本地文件系统、挂载目录和 MinIO / S3

### 6.2 `evaluation_records` 和 `evaluation_steps` 的区别

- `evaluation_records`
  粒度是“每个评估任务一条记录”
- `evaluation_steps`
  粒度是“step trace 中的每一步”

所以：

- 做任务列表、统计汇总，用 `evaluation_records`
- 做轨迹分析、逐步观测和动作导出，用 `evaluation_steps`

### 6.3 CSV 导出是怎么执行的

CSV 导出不是独立存储系统，而是复用当前评估数据服务：

1. 先按 `roots + filters` 发现记录
2. 再按 `query` 做投影、过滤、聚合和排序
3. 最后把结果写为 CSV
4. 如 `output.path` 是 `s3://...`，则再上传到对象存储

## 7. 执行边界

### 7.1 执行类接口会做什么

- `train/async`
- `evaluate`
- `run`
- `jobs/submit`

这类接口会：

- 解析配置
- 连接 Ray
- 组装 runtime env
- 提交远程任务
- 写入日志和 artifact

### 7.2 数据类接口不会做什么

下面这些接口是只读的：

- `/data/evaluations/query`
- `/data/evaluations/detail`
- `/data/evaluations/step-trace/download`
- `/data/evaluations/export/csv`

它们不会：

- 新建 Ray 任务
- 重跑评估
- 修改已有 artifact 内容
- 执行任意 Python 表达式
- 支持任意 SQL

### 7.3 使用边界建议

- 前端做列表、筛选、详情、下载时，优先走数据接口
- 真正需要训练或评估时，再调用执行接口
- 当 step trace 很大时，优先用下载接口或 CSV 导出，不要让详情接口一次塞回过大的 JSON

## 8. 文件选择建议

优先顺序建议：

1. 教程场景先用 `requests/tutorial`
2. 本仓库演示环境先用 `requests/demo`
3. 只有在需要复现旧实验参数时，再看 `requests/satellite_1v1`

如果需要把样例复制到现场环境，优先替换这些字段：

- `ray.address`
- `storage.*`
- `redis.*`
- `model_path`
- 文件服务器或 MinIO 端点
