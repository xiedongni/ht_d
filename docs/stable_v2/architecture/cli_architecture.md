# CLI 架构设计

## 1. 设计目标

CLI 是 `stable_v2` 的主要用户入口，设计目标不是做一个简单命令壳，而是提供完整的实验工作台体验。

CLI 需要解决的问题：

- 项目初始化与接管
- 系统配置和实验配置的交互式维护
- 本地工作目录和远端运行环境的桥接
- 实验提交、状态查询、结果拉取
- 对 Python 与非 Python 资源的统一处理

## 2. CLI 的定位

CLI 既是：

- 项目入口
- 配置入口
- 执行入口
- 结果入口

因此不建议将 CLI 设计成仅负责拼接 HTTP 请求的轻客户端。

## 3. CLI 应作为独立模块

CLI 不应被设计成“整体系统中的一层薄命令包装”，而应是一个独立模块。

建议结构：

```text
cli/
  commands/
  prompts/
  formatters/
  adapters/
```

其中：

- `commands/`
  负责命令组织
- `prompts/`
  负责交互式问答
- `formatters/`
  负责终端输出
- `adapters/`
  负责切换本地模式与远程模式

这样设计的好处是：

- CLI 可以独立演进
- CLI 可以根据模式选择不同调用路径
- 核心系统实现不会被命令行交互逻辑污染
- 后续也可以扩展 TUI 或脚本模式

## 4. CLI 与现有代码的关系

建议结论：

- 入口分为 CLI 和 HTTP 两种
- 核心执行逻辑合并为共享服务层
- 当前阶段优先让 CLI 直接调用本地 Python 应用服务层
- HTTP 服务后续复用同一层

这比“CLI 直接打 HTTP”更适合当前阶段，因为：

- 本地工作目录处理更自然
- 用户不必先部署服务
- 第三方本地资源的支持更容易做对

## 5. 运行模式建议

CLI 应至少支持两种执行模式。

### 5.1 Direct Mode

CLI 直接调用本地 Python 服务层，再连接本地或远程 Ray。

适合：

- 单用户
- 本地工作台
- 快速迭代
- 开发阶段

Direct Mode 的特点：

- CLI 所在机器必须具备完整 Python 依赖
- CLI 所在机器需要能导入本地项目代码
- CLI 所在机器负责渲染实验、组织 bundle、调用执行服务层
- 即使最终连接的是远程 Ray，配置渲染和资源组织仍发生在本地

因此，Direct Mode 更像：

- 本地控制台 + 本地执行服务 + 本地依赖完整

### 5.2 Service Mode

CLI 调用远端服务端，由服务端负责提交和管理任务。

适合：

- 团队共享服务
- 统一治理
- 多用户平台

Service Mode 的特点：

- CLI 本身不要求具备完整训练依赖
- CLI 只需要具备项目解析、配置校验和远端服务访问能力
- 真正的执行依赖由服务端或远端执行环境承担
- CLI 更接近一个远程控制台

因此，Service Mode 更像：

- 本地控制台 + 远端服务入口 + 远端执行环境完整

### 5.3 两种模式的接口切换

为了灵活切换，建议 CLI 不直接调用具体实现，而是通过统一接口调用。

建议至少定义一个 `ExecutionGateway` 概念，提供统一能力：

- `validate_experiment`
- `render_experiment`
- `submit_experiment`
- `query_job`
- `cancel_job`
- `fetch_artifacts`

其下有两个实现：

- `DirectExecutionGateway`
- `ServiceExecutionGateway`

这样 CLI 层只依赖接口，而不依赖某一种具体模式。

### 5.4 推荐策略

当前阶段建议：

- 默认 `direct`
- 可选 `service`
- 命令层语义保持一致

也就是说，用户执行的是同样的命令，只是系统配置决定任务是走本地直连还是远端服务。

同时建议在项目系统配置中显式写出：

- 当前项目默认模式
- 模式切换所需最小信息

例如：

- `execution.mode=direct`
- `execution.service.base_url=http://...`
- `execution.direct.require_full_dependencies=true`

## 6. 命令分层

### 5.1 项目命令

- `init`
- `adopt`
- `status`
- `inspect`
- `doctor`

用途：

- 创建项目
- 接管已有目录
- 检查项目有效性
- 检查环境与依赖

### 5.2 配置命令

- `config list`
- `config show`
- `config validate`
- `config render`
- `config edit system`
- `config edit experiment`
- `config edit storage`
- `config edit runtime`

用途：

- 管理模块配置
- 管理系统配置
- 查看渲染结果
- 交互式修改配置

### 5.3 实验命令

- `experiment list`
- `experiment describe`
- `experiment clone`

用途：

- 管理实验定义
- 后续为 UI 和工作台提供统一概念

### 5.4 运行命令

- `run`
- `sweep`

用途：

- 执行实验
- 展开参数矩阵
- 提交任务

### 5.5 任务命令

- `jobs list`
- `jobs status`
- `jobs logs`
- `jobs result`
- `jobs cancel`
- `jobs resume`
- `jobs interrupt`

### 5.6 产物命令

- `artifacts list`
- `artifacts pull`
- `artifacts open`

### 5.7 存储命令

- `storage status`
- `storage sync`
- `storage verify`

用途：

- 查看当前本地 / 远端存储策略
- 手动同步本地产物
- 检查远端 artifact 是否存在

## 7. 交互式设计

### 6.1 初始化

`init` 应采用分层交互。

必答：

- 项目名称
- 默认 Ray 模式
- 默认执行模式
- 默认工作目录根

可跳过：

- 是否启用远端 artifact 存储
- 是否保留本地日志
- 是否保留本地模型副本
- 是否启用 Redis
- 默认同步策略

### 6.2 修改配置

CLI 应支持交互式修改，而不是要求普通用户直接手改 YAML。

建议提供：

- `config edit system`
- `config edit experiment <name>`
- `config edit storage`
- `config edit runtime`

## 8. CLI 的长期能力边界

CLI 不应只停留在第一阶段功能，而应从一开始就预留以下能力边界：

- 多实验矩阵运行
- profile / preset 机制
- 项目模板市场或模板初始化
- 结果对比
- 运行诊断与环境自检
- 任务复现
- 项目迁移和打包导出

这些能力不必第一阶段全部实现，但命令体系和对象模型应支持后续扩展。

## 9. 用户心智模型

CLI 应尽量让用户围绕下面几个概念工作：

- 项目
- 实验
- 任务
- 产物

而不是让用户围绕：

- HTTP 路径
- runtime_env
- 远端缓存目录
- 临时 bundle

用户最多只需要理解：

- 当前项目是 `direct` 还是 `service` 模式
- 本地产物保存策略是什么
- 任务是否最终跑在远端 Ray 集群上

## 10. 推荐结论

CLI 应被设计成稳定版本的“主入口产品”，而不是运维辅助脚本。

当前阶段建议：

- 设计上按完整工作台产品来思考
- 实现上先落地最小闭环
- 保留 direct / service 两种执行模式
- 保证命令语义和对象模型长期稳定
- 通过模式适配器实现本地模式与远程模式切换

进一步的实现边界可参考：

- [`execution_service.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/architecture/execution_service.md)
- [`runtime_assets.md`](/workspace/RayRL_2/HT-EXP/docs/stable_v2/architecture/runtime_assets.md)
