# Job State Store 设计

## 1. 问题背景

当前作业执行链路里，`RayJobManagerActor` 负责保存：

- job 注册表
- 当前 snapshot
- manager 侧日志
- actor 句柄

这种设计在单个 manager actor 长期存活时可用，但一旦出现下面这些情况，查询链路就会断：

- 远程 detached manager 因代码升级被刷新
- Ray client 连接重建后重新创建 manager
- 本地 direct 模式每次 CLI 命令都是新的 Python 进程
- manager actor 因异常退出被重新创建

根因不是“连接断开”本身，而是：

- job 元数据的真实来源仍然是 actor 内存
- manager 重建后，旧 job 的注册表也随之丢失

## 2. 设计目标

本次改造采用两条线同时推进：

### 2.1 方案 A

尽量复用同一个 manager actor，减少无意义刷新。

### 2.2 方案 B

把 job 状态从“只存在于 actor 内存”改为“持久化存储 + 索引优先查询”。

最终目标：

- CLI 和 HTTP 共享同一套 job 持久化与查询机制
- manager 刷新后，旧 job 仍然可以查询
- 本地 direct、`start-local`、HTTP service、远程 Ray 集群都能使用同一套底层机制
- 正常查询路径不扫描全部 job 目录

## 3. 核心原则

### 3.1 索引优先

查询 `job_id` 时，先查索引，再根据索引定位实体文件。

不采用：

- 递归扫描所有 job 目录
- 每次 list 都重新遍历整个 artifacts 树

### 3.2 持久化是状态真源，内存是热缓存

manager / actor 内存仍然保留，用于：

- live actor 交互
- 快速返回最新运行状态

但它不再是唯一真源。

### 3.3 提交和查询共享同一配置模型

项目模式下使用：

- `system.job_store`

原始 HTTP JSON 模式下使用：

- 顶层 `job_store`

两者最终都归一为同一份运行时配置。

## 4. 数据模型

当前已经实现两种 backend：

- `filesystem`
- `minio` / `s3_compatible`

目录布局：

```text
<job_store.root_dir>/
  jobs/
    <job_id>/
      snapshot.json
      logs.jsonl
  index/
    000.json
    001.json
    ...
```

### 4.1 snapshot.json

保存完整 job snapshot，包括：

- `job_id`
- `task`
- `status`
- `message`
- `created_at / updated_at / started_at / finished_at`
- `result`
- `error`
- `completed_iterations / total_iterations / progress_percent`
- `metadata`

### 4.2 logs.jsonl

按行追加的 job 日志，保存：

- `time`
- `stage`
- `message`
- `extra`

### 4.3 shard index

索引文件保存 job 摘要，不保存全量结果。

索引项至少包括：

- `job_id`
- `task`
- `status`
- `message`
- `created_at / updated_at`
- `completed_iterations / total_iterations / progress_percent`
- `snapshot_path`
- `logs_path`

这样：

- `get(job_id)` 先查索引，再读 snapshot
- `list_jobs()` 主要依赖索引完成
- prefix 查询只扫描索引文件，不扫描 job 实体目录

## 5. 配置模型

推荐项目级配置：

```yaml
system:
  ray:
    mode: remote
    address: ray://192.168.99.242:10001
  job_store:
    enabled: true
    backend: filesystem
    root_dir: ./artifacts/job_store
    index:
      root_dir: ./artifacts/job_store/index
      shard_count: 256
      authoritative: true
```

原始 HTTP JSON 也支持：

```json
{
  "task": "train",
  "job_store": {
    "enabled": true,
    "backend": "filesystem",
    "root_dir": "/shared/path/job_store",
    "index": {
      "root_dir": "/shared/path/job_store/index",
      "shard_count": 256,
      "authoritative": true
    }
  }
}
```

说明：

- `root_dir` 建议指向稳定、可复用的持久化路径
- 如果是远程集群，`filesystem` backend 需要该路径对执行侧可见
- `minio` backend 下：
  - `bucket` 指向对象存储桶
  - `root_dir` / `index.root_dir` 表示对象前缀
  - `local_cache_dir` 只用于本地缓存下载下来的 `snapshot.json` / `logs.jsonl`

MinIO 示例：

```yaml
system:
  ray:
    mode: remote
    address: ray://192.168.99.242:10001
  job_store:
    enabled: true
    backend: minio
    bucket: ht-exp
    root_dir: rayexp/job-store
    local_cache_dir: ./artifacts/cache/job_store
    s3:
      endpoint_url: http://127.0.0.1:9000
      access_key_id: minioadmin
      secret_access_key: minioadmin
      region_name: us-east-1
      addressing_style: path
      verify_ssl: false
    index:
      root_dir: rayexp/job-store/index
      shard_count: 256
      authoritative: true
```

## 6. 执行链路

### 6.1 提交阶段

`ExecutionService.submit_experiment`
-> 渲染实验配置
-> 把 `system.job_store` 注入最终提交配置
-> `JobBackendAdapter.submit_job`
-> `RayJobManagerActor.submit_job`

在 manager 侧：

- 创建 pending snapshot
- 写入 index + snapshot
- 追加 manager 日志

### 6.2 运行阶段

`ManagedJobActor` 在关键状态变化时持久化：

- start
- progress 更新
- checkpoint 保存
- pause / cancel / failed / succeeded

这样即使 manager 被刷新，已经运行过的 job 仍有可恢复状态。

### 6.3 查询阶段

正常顺序：

1. 先看当前 manager 内存里是否有 live record
2. 如果有 actor，则优先返回 actor 最新 snapshot
3. 如果 manager 内存缺失，则回退到 `JobStateStore`

因此 manager 重建后的查询行为变成：

- 不是“找不到 job”
- 而是“从持久化索引恢复 job 信息”

## 7. 为什么不扫描全部目录

用户之前明确指出，恢复时扫描全部 job 目录效率太低，这个判断是对的。

因此当前设计把“遍历所有 job 目录恢复索引”降级为未来可选的修复工具，而不是正常查询路径。

正常路径始终是：

- index first
- entity second
- no full job tree scan

## 8. 当前实现边界

第一版已经实现：

- `filesystem` backend
- `minio` / 对象存储 backend
- shard index
- manager 与 managed actor 双侧持久化
- manager 刷新后的 `get_job / list_jobs / get_logs` 回退
- CLI / HTTP 共享同一底层恢复逻辑

当前还未实现：

- index rebuild / repair 命令
- step trace / frame 数据的统一持久化索引

## 9. 测试策略

本次改造重点验证三层：

- store 单元测试
  验证 snapshot / logs / prefix lookup / shard index
- manager 生命周期测试
  验证本地 manager reset 后，旧 job 仍可查询
- ExecutionService / 配置测试
  验证项目级 `system.job_store` 能正确下传到共享执行链路

## 10. 与执行服务的关系

该设计不是独立旁路，而是 `ExecutionService` 的一部分基础设施能力。

补充阅读：

- [`execution_service.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/execution_service.md)
- [`../reference/config_model.md`](/workspace/RayRL_2/HT-EXP/docs/reference/config_model.md)
