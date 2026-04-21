# CLI / HTTP / Ray 关系说明

本文档说明 CLI、HTTP 服务和 Ray 集群之间的关系，以及为什么三者不是各自独立的一套执行系统。

## 1. 三者的角色

CLI

- 面向单用户和无前端场景
- 负责项目识别、配置装配、命令行交互
- 可以直接调用本地 Python 服务层
- 也可以切换到 HTTP 服务模式

HTTP 服务

- 面向前端、远端调用方和多用户平台
- 负责接收 JSON 请求、校验输入、返回任务结果
- 不应复制一套独立的实验执行逻辑

Ray 集群

- 负责实际的任务调度和执行
- 可以是远程集群，也可以是本地常驻集群
- 不直接承担 CLI 和 HTTP 的用户交互职责

## 2. 当前调用链

当前实际关系可以简化为：

```text
CLI direct
  -> ExecutionService
  -> Job backend adapter
  -> Ray manager / Ray job manager
  -> Ray

CLI service
  -> HTTP API
  -> HTTP service handler
  -> ExecutionService or raw-config adapter
  -> Job backend adapter
  -> Ray manager / Ray job manager
  -> Ray

HTTP
  -> HTTP service handler
  -> ExecutionService or raw-config adapter
  -> Job backend adapter
  -> Ray manager / Ray job manager
  -> Ray
```

其中：

- 项目化实验接口优先走 `ExecutionService`
- 直接 JSON 配置接口当前仍通过 raw-config adapter 兼容旧执行链

因此：

- CLI 与 HTTP 是两种入口
- 任务后端和 Ray 执行链路是共享的
- 不是 CLI 自己跑一套、HTTP 再跑另一套

## 3. 为什么 CLI 不只是 HTTP 壳

CLI 当前仍保留 direct 模式，原因主要有三点：

1. 本地项目目录、源码和资源的解析更自然
2. 没有 HTTP 服务时，CLI 仍然可以作为一等入口
3. 本地测试和快速迭代时，不必先部署服务

因此，CLI 不是简单的 HTTP 客户端，而是一个可以直接驱动本地应用服务层的入口。

## 4. 为什么还需要显式 Ray 管理命令

仅靠配置文件中的 `system.ray.address` 不足以支撑完整使用体验，原因包括：

- 用户并不总是愿意手工改配置文件
- 需要快速切换远程 Ray、本地常驻 Ray 和临时本地 Ray
- 需要显式看到当前项目到底连接到了哪里
- 需要在远程集群不可用时有本地 fallback 方案

因此 CLI 需要补充显式命令：

- `rayexp ray status`
- `rayexp ray connect`
- `rayexp ray disconnect`
- `rayexp ray start-local`
- `rayexp ray stop-local`

## 5. 临时本地 Ray 与常驻本地 Ray 的区别

临时本地 Ray

- 当项目没有配置 Ray 地址，且 direct 模式发起执行时使用
- 生命周期跟随当前 CLI 进程
- 适合最小 smoke 测试
- 不适合跨多次 CLI 命令查询任务

常驻本地 Ray

- 通过 `rayexp ray start-local` 启动
- 生命周期独立于单次 CLI 进程
- 可以持久化任务管理状态
- 更适合作为“没有远程集群时的本地开发集群”

## 6. 当前推荐策略

单机开发或快速测试：

- 使用 `rayexp ray start-local`
- 或者接受临时本地 Ray，只做一次性 smoke

需要稳定任务管理：

- 使用远程 Ray 集群
- 或使用本地常驻 Ray

需要多用户统一入口：

- 使用 HTTP 服务模式
- 由服务端统一连接 Ray
