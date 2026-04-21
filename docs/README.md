# 文档目录

当前文档按“使用入口 -> 细节说明 -> 历史资料”组织。

## 先看什么

- 如果你要走当前推荐的个人 CLI 项目主流程：
  [`guides/getting-started.md`](/workspace/RayRL_2/HT-EXP/docs/guides/getting-started.md)
- 如果你要创建一个多用户共享的 HTTP 服务项目：
  [`http_api_guide.md`](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)
  [`../examples/http_project_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/http_project_demo/README.md)
- 如果你要启动 HTTP 服务并调接口：
  [`http_api_guide.md`](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)
- 如果你要直接找可运行的 HTTP JSON 样例、数据查询样例和使用边界：
  [`http_examples_guide.md`](/workspace/RayRL_2/HT-EXP/docs/http_examples_guide.md)
- 如果你要逐字段理解 JSON 配置：
  [`json_config_reference.md`](/workspace/RayRL_2/HT-EXP/docs/json_config_reference.md)
- 如果你要判断某个依赖该放 `runtime_env`、服务环境还是节点镜像：
  [`runtime_env_dependency_guide.md`](/workspace/RayRL_2/HT-EXP/docs/runtime_env_dependency_guide.md)
- 如果你要看当前 KubeRay 集群如何把运行时包持久化到 Pod 重建后：
  [`kuberay_runtime_package_persistence.md`](/workspace/RayRL_2/HT-EXP/docs/kuberay_runtime_package_persistence.md)
- 如果你要看这次远程 Ray / HTTP / CLI 联调里踩过的坑、根因和修复顺序：
  [`rayexp_remote_http_cli_debug_summary_20260410.md`](/workspace/RayRL_2/HT-EXP/docs/rayexp_remote_http_cli_debug_summary_20260410.md)
- 如果你要给前端做动态配置界面：
  [`config_template_guide.md`](/workspace/RayRL_2/HT-EXP/docs/config_template_guide.md)
- 如果你要实现或接入计算图环境：
  [`compute_graph_implementation.md`](/workspace/RayRL_2/HT-EXP/docs/compute_graph_implementation.md)
  [`compute_graph_user_manual.md`](/workspace/RayRL_2/HT-EXP/docs/compute_graph_user_manual.md)
- 如果你要理解多星环境参数：
  [`mul_env_satellite_config.md`](/workspace/RayRL_2/HT-EXP/docs/mul_env_satellite_config.md)
- 如果你要理解卫星仿真组件、推进器/传感器接入和环境解耦：
  [`simulation_components_guide.md`](/workspace/RayRL_2/HT-EXP/docs/simulation_components_guide.md)
- 如果你要看当前主 Python 系统的架构设计：
  [`architecture/overview.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/overview.md)
- 如果你要看作业状态为什么能在 manager 刷新后继续查询，以及索引优先恢复的设计：
  [`architecture/job_state_store.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/job_state_store.md)
- 如果你要看当前项目化 CLI / Ray / artifact 体系：
  [`guides/getting-started.md`](/workspace/RayRL_2/HT-EXP/docs/guides/getting-started.md)
  [`guides/storage-and-artifacts.md`](/workspace/RayRL_2/HT-EXP/docs/guides/storage-and-artifacts.md)
  [`guides/config-resolution-reference.md`](/workspace/RayRL_2/HT-EXP/docs/guides/config-resolution-reference.md)
- 如果你要确认哪些是当前主入口、哪些只是旧入口遗留：
  [`../configs/README.md`](/workspace/RayRL_2/HT-EXP/configs/README.md)

## 文档分组

### 服务与接口

- [`http_api_guide.md`](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)
  HTTP 服务启动、接口列表、请求/响应示例、文件服务联动。
- [`http_examples_guide.md`](/workspace/RayRL_2/HT-EXP/docs/http_examples_guide.md)
  HTTP 请求样例目录、数据查询样例、推荐用法、查询键和执行边界。
- [`json_config_reference.md`](/workspace/RayRL_2/HT-EXP/docs/json_config_reference.md)
  请求 JSON 每个模块、字段、默认补全和存储重写规则。
- [`runtime_env_dependency_guide.md`](/workspace/RayRL_2/HT-EXP/docs/runtime_env_dependency_guide.md)
  Ray `runtime_env`、服务环境、节点镜像三者的依赖边界与推荐放置表。
- [`kuberay_runtime_package_persistence.md`](/workspace/RayRL_2/HT-EXP/docs/kuberay_runtime_package_persistence.md)
  当前 242 KubeRay 集群的运行时包持久化方法、实操结果和限制说明。
- [`rayexp_remote_http_cli_debug_summary_20260410.md`](/workspace/RayRL_2/HT-EXP/docs/rayexp_remote_http_cli_debug_summary_20260410.md)
  记录这次远程集群、HTTP 服务和 CLI 联调时遇到的问题、根因、修复动作与验证结果。
- [`config_template_guide.md`](/workspace/RayRL_2/HT-EXP/docs/config_template_guide.md)
  模块化模板、筛选方式、UI schema、前端动态表单约定。

### Python 系统设计

- [`architecture/overview.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/overview.md)
  当前主 Python 系统架构总览。
- [`architecture/job_state_store.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/job_state_store.md)
  job 状态持久化、索引优先恢复、manager 刷新后的查询链路。
- [`guides/getting-started.md`](/workspace/RayRL_2/HT-EXP/docs/guides/getting-started.md)
  当前项目化 CLI 的快速上手入口。
- [`guides/config-resolution-reference.md`](/workspace/RayRL_2/HT-EXP/docs/guides/config-resolution-reference.md)
  配置从哪里读取、如何解析 ref、如何合并成最终运行时配置，以及 storage / sweep / parallelism 的真实语义。
- [`/examples/http_project_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/http_project_demo/README.md)
  最小的 service-first 项目样例，对应 `rayexp init --profile http`。
- [`/examples/stable_v2_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/README.md)
  可真实运行的项目化样例，覆盖自定义源码、第三方库和本地资源。

遗留说明：

- `docs/stable_v2/` 仅保留旧路径镜像，便于已存在链接继续可用
- 仓库根目录 `configs/` 仅保留旧入口链路参考，不再作为当前主运行配置源
- 原始手写 HTTP 启动脚本不再是推荐主路径，优先使用项目化 `--profile http` + `rayexp service start`
- 新内容和后续维护以 `docs/architecture/`、`docs/guides/`、`docs/reference/`、`docs/roadmap/` 为主

### 计算图与环境

- [`compute_graph_implementation.md`](/workspace/RayRL_2/HT-EXP/docs/compute_graph_implementation.md)
  当前计算图运行时设计与代理环境接入方式。
- [`compute_graph_user_manual.md`](/workspace/RayRL_2/HT-EXP/docs/compute_graph_user_manual.md)
  环境作者如何写带注解的图执行节点。
- [`benchmarks/README.md`](/workspace/RayRL_2/HT-EXP/docs/benchmarks/README.md)
  计算图基准原始数据、可视化脚本和图表输出说明。
- [`mul_env_satellite_config.md`](/workspace/RayRL_2/HT-EXP/docs/mul_env_satellite_config.md)
  多星环境参数、策略配置和奖励字段说明。
- [`simulation_components_guide.md`](/workspace/RayRL_2/HT-EXP/docs/simulation_components_guide.md)
  仿真组件设计、推进器/传感器接入、动作/观测桥接和可替换性说明。

### 历史说明

- [`legacy/refactor_usage_guide.md`](/workspace/RayRL_2/HT-EXP/docs/legacy/refactor_usage_guide.md)
  一次较大重构后的整体说明，适合追溯设计演进。
- [`legacy/rllib_refactor_usage.md`](/workspace/RayRL_2/HT-EXP/docs/legacy/rllib_refactor_usage.md)
  RLlib 替换旧训练路径时的迁移说明。

## 和 README 的关系

- 根 [`README.md`](/workspace/RayRL_2/HT-EXP/README.md) 只保留项目概览、目录导航和高频入口。
- 本目录页负责把文档按主题分组，避免 README 继续膨胀成手册。
