# HTTP 示例目录

这个目录收拢当前仓库内可直接用于 HTTP 服务的请求样例，避免继续把示例 JSON 散落在 `others/`、`examples/configs/` 和文档正文中。

详细说明请直接看：

- [docs/http_examples_guide.md](/workspace/RayRL_2/HT-EXP/docs/http_examples_guide.md)

## 目录结构

- [requests/tutorial](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/tutorial)
  文档中直接引用的教程样例，优先保证可读性和当前推荐写法。
- [requests/demo](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/demo)
  面向仓库内 demo 环境的 HTTP 请求样例。
- [requests/satellite_1v1](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/satellite_1v1)
  历史 1v1 卫星实验样例，结构仍兼容当前服务，但部分文件带固定的模型路径、对象存储路径或集群地址，使用前应按现场环境改值。
- [data](/workspace/RayRL_2/HT-EXP/examples/http_examples/data)
  数据接口样例，包括评估列表查询、详情查询、step trace 下载和 CSV 导出。

## 当前推荐

如果只需要一组“当前项目下优先使用”的 HTTP 样例，先看下面这几个：

- [http_tutorial_quick_minio_train.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/tutorial/http_tutorial_quick_minio_train.json)
  远程 Ray + MinIO 的卫星训练请求。
- [http_tutorial_quick_minio_evaluate.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/tutorial/http_tutorial_quick_minio_evaluate.json)
  与上面训练配置匹配的独立评估请求。
- [http_evaluate_satellite_gaussian_multiplicative_noise.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/tutorial/http_evaluate_satellite_gaussian_multiplicative_noise.json)
  评估阶段对训练智能体观测加入高斯乘法噪声的请求。
- [http_evaluate_with_full_step_trace.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/tutorial/http_evaluate_with_full_step_trace.json)
  评估时导出完整 step trace 的请求。
- [query_evaluations_minio.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/data/query_evaluations_minio.json)
  评估列表查询示例。
- [export_evaluations_csv_minio.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/data/export_evaluations_csv_minio.json)
  把已有评估结果导出成 CSV 的示例。

## 约定

- 执行类样例允许两种写法：
  - 顶层直接放运行配置
  - 用 `{"config": {...}}` 包一层
- 当前推荐优先使用：
  - `environment` 只放环境入口
  - `simulation` 单独放底层仿真参数
- 历史扁平 `environment` 写法仍兼容，但新样例不再继续扩散这种写法。
- 数据接口样例不会触发 Ray 任务，只会读取已有 artifact。
