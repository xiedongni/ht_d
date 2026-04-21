# 执行服务架构

## 1. 目标

执行服务层是当前 Python 系统的核心。它负责把 CLI 或 HTTP 的用户动作，转换为统一的项目解析、配置渲染、任务提交和结果查询流程。

## 2. 设计原则

- CLI 和 HTTP 共享
- 入口层不直接触碰 Ray / storage 细节
- 配置渲染与执行解耦
- artifact 计划与 job 提交解耦
- job 查询不依赖单个 manager actor 内存

## 3. 推荐服务拆分

建议至少拆成以下逻辑服务：

- `ProjectService`
- `ConfigService`
- `RuntimeService`
- `ExecutionService`
- `ArtifactService`
- `HookService`

## 4. 典型流程

一个训练任务的推荐流程：

1. `ProjectService.open_project`
2. `ConfigService.render_experiment`
3. `RuntimeService.preview_bundle`
4. `ArtifactService.build_artifact_plan`
5. `ExecutionService.submit_experiment`
6. `JobStateStore.persist_snapshot`
7. `HookService.dispatch_event(job_submitted)`

## 5. 与当前代码的关系

该服务层不替代现有底层执行路径，而是：

- 向上屏蔽复杂度
- 向下复用现有能力

建议复用：

- 当前任务执行主链路
- job 生命周期管理
- artifact index 持久化
- runtime workspace 处理
- job state store / index-first lookup

## 6. 推荐边界

入口层负责：

- 参数输入
- 交互问题
- 输出呈现

执行服务层负责：

- 业务用例
- 渲染与装配
- 调用底层适配器

适配器负责：

- Ray
- 存储
- Hook 执行
- Redis

## 7. JobStateStore

当前执行服务在 job 查询这一层已经不再假设：

- manager actor 一定长期存活
- 旧 job 一定还能在 actor 内存中找到

现在的共享链路是：

- 提交时把 `job_store` 注入最终运行配置
- manager 和 managed actor 在关键状态变化时持久化 snapshot / logs
- 查询时优先使用 live actor
- 如果 manager 已刷新或内存记录丢失，则回退到持久化索引

详细设计见：

- [`job_state_store.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/job_state_store.md)
