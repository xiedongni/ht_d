# Python 系统架构总览

## 1. 目标

当前 Python 侧系统的目标不是简单补几个功能，而是建立一套长期可扩展、用户可直接使用的实验工作台架构。

核心目标：

- 以 CLI 作为无前端场景下的一等入口
- 以本地项目工作台作为用户主心智模型
- 保持对现有 Ray/RLlib 执行链路的兼容
- 将系统配置、实验配置、运行时资源、artifact、钩子这些能力拆成稳定边界
- 为后续前端、服务端和平台化部署保留扩展空间

## 2. 核心原则

### 2.1 本地优先

- 用户默认围绕本地项目目录工作
- 当前目录就是默认工作目录
- 用户不必先理解 `runtime_env`、远端打包路径、artifact URL 等内部概念

### 2.2 入口双模式，核心单实现

未来会存在两个入口：

- CLI
- HTTP / 服务端

但业务逻辑不应有两套实现。建议两者共享同一套应用服务层。

### 2.3 系统配置与实验配置分离

需要显式区分：

- 系统如何运行
- 本次实验要跑什么

这样才能降低认知复杂度，并支持交互式配置维护。

### 2.4 仿真环境与任务分离

一个仿真环境可以承载多个任务。

因此：

- 仿真环境负责世界演化和底层状态
- 任务负责目标、奖励、终止、动作和任务视角观测

## 3. 总体分层

推荐架构：

```text
CLI / HTTP
   -> Application Services
   -> Domain Preparation
   -> Infrastructure Adapters
   -> Existing Execution Runtime
```

其中：

- `Application Services`
  面向用户动作和平台用例
- `Domain Preparation`
  负责项目、配置、实验、运行时资源的装配
- `Infrastructure Adapters`
  负责 Ray、存储、artifact、hook、Redis 等外部能力
- `Existing Execution Runtime`
  复用当前执行链路

## 4. 关键对象

建议稳定下来的核心对象包括：

- `Project`
  本地项目工作台
- `SystemConfig`
  项目级默认系统配置
- `EnvironmentSpec`
  仿真环境定义
- `TaskSpec`
  任务定义
- `AlgorithmSpec`
  算法定义
- `ExperimentSpec`
  实验装配定义
- `RuntimeBundleSpec`
  运行时资源清单
- `JobSpec`
  一次提交任务的完整执行描述

## 5. 文档导航

详细设计请继续看：

- CLI 架构：[`cli_architecture.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/cli_architecture.md)
- 执行服务架构：[`execution_service.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/execution_service.md)
- job 持久化与恢复：[`job_state_store.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/job_state_store.md)
- 仿真环境与任务拆分：[`environment_task.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/environment_task.md)
- 钩子架构：[`hooks.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/hooks.md)
