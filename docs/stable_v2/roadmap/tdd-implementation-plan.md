# stable_v2 TDD 实施计划

## 1. 实施目标

这份文档保留的是旧命名阶段的设计记录。当前实现已经收敛到 `src.application`、`src.cli`、`src.http`，但仍然建议不要从 CLI 命令层直接开始写，而应先落一层稳定的领域装配与执行接口。

第一阶段目标是跑通下面这条最小主链路：

1. 识别项目工作台
2. 读取系统配置和实验配置
3. 组合环境、任务、算法、存储模块
4. 预览运行时 bundle
5. 通过统一执行网关提交任务

这条主链路一旦稳定，CLI 和 HTTP 才能共享同一套应用服务层。

## 当前完成状态

已完成：

- `ProjectService`
- `ConfigService`
- `RuntimeService`
- `ArtifactService`
- `ExecutionService`
- `DirectExecutionGateway`
- `ServiceExecutionGateway`
- 环境 / 任务桥接
- Hook 服务骨架
- `sweep` 参数矩阵展开与批量提交
- CLI 主链路
- 可运行样例项目 `examples/stable_v2_demo`
- 样例项目真实训练集成测试

仍在后续阶段：

- 交互式 `config edit`
- 更完整的存储管理子命令
- Hook 的具体执行器和更多事件类型

## 2. TDD 原则

采用严格的测试优先顺序：

1. 先写契约测试
2. 再写最小实现
3. 每完成一个阶段就跑该阶段测试
4. 阶段通过后再进入下一层能力

第一阶段不追求一次做完全部功能，而是优先固定稳定边界。

## 3. 第一阶段范围

第一阶段只覆盖下面五个模块：

- `ProjectService`
- `ConfigService`
- `RuntimeService`
- `ExecutionGateway`
- 环境 / 任务桥接层

暂不在第一阶段完整实现：

- Hook 执行器
- 远端 Service Mode 的真实 HTTP 交互
- 完整 artifact 双写与同步策略
- 全量并行化调度策略

这些能力先通过接口和数据结构留出扩展点。

## 4. 目录建议

第一阶段建议新增：

```text
src/application/
src/cli/
  __init__.py
  services/
    __init__.py
    project_service.py
    config_service.py
    runtime_service.py
    execution_service.py
  gateways/
    __init__.py
    base.py
    direct.py
    service.py
  model/
    __init__.py
    project.py
    experiment.py
    runtime_assets.py
```

测试目录建议新增：

```text
tests/rayexp/
  conftest.py
  test_project_service.py
  test_config_service.py
  test_runtime_service.py
  test_execution_gateway.py
```

## 5. 分阶段实施

### Phase 1: 项目工作台识别

先写测试：

- 从任意子目录向上找到 `.rayexp/project.yaml`
- `open_project` 返回标准路径字段
- 非项目目录给出明确异常

再实现：

- 项目根查找
- 项目结构对象
- 路径标准化

### Phase 2: 配置渲染与环境/任务桥接

先写测试：

- 能读取 `configs/environments/*.yaml`
- 能读取 `configs/tasks/*.yaml`
- 能读取 `configs/algorithms/*.yaml`
- 能读取 `experiments/*.yaml`
- 能把环境与任务桥接成当前执行链路可接受的配置
- 缺失模块引用时返回结构化校验错误

再实现：

- 配置加载器
- 模块注册解析
- 深合并与覆盖规则
- 兼容当前底层执行结构的桥接层

### Phase 3: 运行时资源预览

先写测试：

- 自动识别 `src/` 为 Python Sources
- 自动识别 `resources/bin`、`resources/lib` 为 Native Assets
- 自动识别 `resources/data`、`resources/models` 为 Data Assets
- 生成最小 `runtime_env_plan`

再实现：

- 资源扫描
- 资源分类
- 运行时 bundle 预览模型

### Phase 4: Direct Execution Gateway

先写测试：

- CLI 层通过统一接口调用执行
- `DirectExecutionGateway` 只依赖共享执行服务
- 返回值满足稳定契约

再实现：

- 网关基类
- Direct Mode 网关
- 和现有执行链路的适配

### Phase 5: Artifact Plan

先写测试：

- 系统配置可定义本地 / 远端 / 双写策略
- `render_experiment` 输出 `artifact_plan`

再实现：

- artifact policy 解析
- 与现有 `storage_utils` 的映射

### Phase 6: Service Mode、Hook、并行化

这一阶段先做接口，不急于完整实现。

先写测试：

- `ServiceExecutionGateway` 与 Direct Gateway 共享同一命令语义
- Hook 事件对象与分发接口稳定
- 并行化配置能够进入渲染结果

再实现：

- Service 网关
- Hook 骨架
- 并行化配置装配

## 6. 第一阶段验收标准

第一阶段完成时，至少应满足：

- 本地项目目录可被稳定识别
- 系统配置与实验配置可以分层读取
- 环境与任务在配置层分离，但能桥接到当前运行链路
- CLI 后续可直接复用 `render_experiment` 和 `submit_experiment`
- Direct Mode 可以在不依赖 HTTP 的情况下提交任务

## 7. 当前测试优先级

当前最先落地的测试用例顺序建议为：

1. `test_project_service.py`
2. `test_config_service.py`
3. `test_runtime_service.py`
4. `test_execution_gateway.py`

这四组测试通过后，再开始补 `ArtifactService` 与 `Hook`。
