# 运行时资源与第三方库导入

## 1. 目标

`stable_v2` 需要支持的不只是 Python 源码，还包括：

- 第三方 Python 库
- 本地 wheel 或 requirements
- DLL / SO / EXE
- 模型文件
- 数据文件
- 自定义脚本

因此需要一个独立的“运行时资源模块”来负责这些内容的组织、打包、注入和远端可用性。

## 2. 为什么必须单独设计

如果把这些问题散落在：

- CLI
- 配置系统
- Ray runtime_env
- 任务提交逻辑

里分别处理，后续会非常难维护。

建议把它们统一抽象为：

- 资源声明
- 资源打包
- 资源注入
- 资源校验

四个阶段。

## 3. 资源分类

建议统一划分为四类：

### 3.1 Python Sources

包括：

- 本地 `src/`
- 自定义包源码
- 可直接加入 `PYTHONPATH` 的目录

### 3.2 Python Dependencies

包括：

- `requirements.txt`
- 本地 wheel
- wheelhouse
- 预定义 conda / uv 环境描述

### 3.3 Native Assets

包括：

- `.dll`
- `.so`
- `.dylib`
- `.exe`
- 可执行脚本

### 3.4 Data Assets

包括：

- 配置模板
- 模型文件
- 静态数据
- 评估辅助文件

## 4. Direct Mode 与 Service Mode 的差异

这部分和 CLI 模式直接相关。

### 4.1 Direct Mode

Direct Mode 下，CLI 所在机器需要：

- 能导入项目本地 Python 代码
- 能执行配置渲染
- 能构建运行时资源清单
- 在必要时具备完整本地 Python 依赖

因此 Direct Mode 对本地环境要求更高。

### 4.2 Service Mode

Service Mode 下，CLI 更接近远端控制台。

CLI 本身可以不具备完整训练依赖，但至少需要：

- 能读取项目目录
- 能解析和校验项目配置
- 能通过约定方式把资源描述发送到远端

真正的资源解析、依赖安装和运行时注入，主要由远端服务或远端执行环境承担。

## 5. 建议的资源模型

建议在系统内部定义 `RuntimeAssetSpec` 或等价概念，至少包含：

- `kind`
  资源类型
- `source`
  本地路径或引用
- `mount_mode`
  如何注入
- `target`
  远端目标位置
- `env_vars`
  是否需要配套环境变量

## 6. 导入策略建议

### 6.1 Python Sources

建议优先通过：

- `py_modules`
- 或项目源码目录映射

来处理。

### 6.2 Python Dependencies

建议优先通过：

- 预装环境
- requirements / wheelhouse
- conda / uv 描述

来处理。

不建议把所有依赖都混成源码目录的一部分。

### 6.3 Native Assets

Native Assets 需要考虑的不只是文件传过去，还包括：

- 远端目录结构
- 可执行权限
- 动态库查找路径
- 平台兼容性
- PATH / LD_LIBRARY_PATH 配置

因此 Native Assets 应被视为专门的一类资源，而不是普通文件。

### 6.4 Data Assets

Data Assets 应重点关注：

- 相对路径稳定性
- 远端可访问性
- 本地与远端缓存策略

## 7. 推荐目录约定

推荐项目目录中使用：

- `src/`
- `resources/bin/`
- `resources/lib/`
- `resources/data/`
- `resources/models/`

这样 CLI 和执行服务层更容易做自动发现。

## 8. 资源处理流程

推荐流程：

1. 识别项目资源目录
2. 生成资源清单
3. 按类型分类
4. 生成运行时注入策略
5. 生成远端 bundle 计划
6. 在任务启动前进行资源可用性校验

## 9. 与当前系统的关系

当前已有这些基础能力可复用：

- `ray.runtime_env.py_modules`
- `ray.runtime_env.working_dir`
- `runtime_extensions.workspaces`

但在 `stable_v2` 中，这些只应作为内部实现手段，而不应成为用户主心智模型。

## 10. 推荐结论

运行时资源与第三方库导入应被设计成独立模块，而不是零散附着在 CLI、配置或 Ray 参数上。

这既有利于：

- Direct Mode
- Service Mode
- 本地资源目录
- 非 Python 资源支持

也有利于后续扩展更复杂的项目类型。

