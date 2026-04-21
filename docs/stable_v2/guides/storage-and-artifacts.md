# 存储与产物

本文档说明 CLI 用户如何理解本地输出、远端 artifact 存储以及两者的关系。

## 1. 三种存储语义

CLI 视角下的目标存储模式仍是三种，当前稳定实现已经覆盖：

- 本地文件系统输出
- 本地缓存 + 远端对象存储持久化

### 1.1 `local_only`

适合：

- 本地调试
- 单用户
- 小规模实验

特点：

- 日志、模型、评估结果都主要保存在本地项目目录

### 1.2 `remote_only`

适合：

- 团队共享
- 统一归档
- 远端训练

特点：

- 正式 artifact 都保存在远端
- 本地只保留少量状态或索引

### 1.3 `local_cache_and_remote_persist`

推荐作为默认模式。

特点：

- 本地保留调试所需副本
- 远端保存正式结果
- 更适合长期追溯和团队协作

## 2. 当前已实现的本地产物结构

当前训练 / 评估完成后，结果会落到：

```text
artifacts/exported/jobs/<job_id>/<task>/
  checkpoints/
  logs/service/
  logs/coordinator/
  evaluation/
  artifact_index.json
```

需要特别注意：

- 现有 RLlib 保存路径名默认仍叫 `model.zip`
- 但对 RLlib 来说它实际可能是一个 checkpoint 目录，而不是单个 zip 文件
- `artifact_index.json` 会记录真实路径，CLI 和后续服务端应以索引为准
- 对于 `stable_v2` 项目样例，这些本地路径当前按项目根目录记录为相对路径
- 如果任务没有执行评估，`evaluationResultsPath` 应为 `null`，而不是预留一个并不存在的路径

## 3. 本地目录建议

推荐本地使用：

- `outputs/`
  放本地运行输出
- `artifacts/`
  放 artifact 缓存和索引
- `logs/`
  放本地日志

## 4. 远端 artifact

远端 artifact 通常包括：

- 模型文件
- checkpoint
- 评估结果
- artifact index
- 正式日志

CLI 用户通常不必关心底层后端细节，只需在系统配置中选择存储模式。

当前已支持的远端对象存储后端：

- `minio`
- `s3`
- `s3_compatible`

配置要点：

- 任务会先在本地 staging 目录生成 artifact
- 然后再把模型、日志、评估结果、step trace、artifact index 上传到对象存储
- 结果中的路径会尽量重写为可直接下载的预签名 URL；如果无法生成预签名，则保留 `s3://bucket/key` 形式

MinIO 示例可参考：

- [minio_remote_242.yaml](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/configs/storages/minio_remote_242.yaml)
- [train_eval_satellite_remote_minio.yaml](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/experiments/train_eval_satellite_remote_minio.yaml)

## 4.1 与 K3s / MinIO 部署的对应关系

当前 Python 侧已经支持把 artifact 直接写入 S3 兼容对象存储，因此和 K3s + MinIO 的组合是直接兼容的。

建议的职责分层如下：

- Java / 上层调度系统
  负责 `run_id`、业务索引、任务入口记录
- Ray / Python 执行层
  负责训练、评估、step trace、checkpoint、日志产出
- MinIO
  负责大文件和正式 artifact 持久化
- 数据库
  只保存轻量索引，不保存大体积 step 正文

当前仓库已经落地的部分：

- `storage.backend: minio | s3 | s3_compatible`
- checkpoint、日志、评估结果、step trace、artifact index 上传
- 结果路径重写为预签名 URL 或 `s3://bucket/key`

当前还没有在 Python 服务层内置实现、但架构上兼容的部分：

- manifest / chunk 级 step 数据组织
- MySQL 索引写入
- 按 `run_id` 的统一业务编排

这意味着当前版本可以先把 MinIO 当作共享 artifact 仓库直接使用；如果后续接入 Java/MySQL，只需要在外层增加索引与编排，不需要推翻现有对象存储写入逻辑。

## 5. 常用命令

拉取任务产物：

```bash
rayexp artifacts pull <job_id>
```

查看任务产物：

```bash
rayexp artifacts list <job_id>
```

## 6. 本地资源目录

推荐统一管理：

- `resources/bin/`
- `resources/lib/`
- `resources/data/`
- `resources/models/`

这样 CLI 才能稳定地识别并组织这些内容到远端运行时。

## 7. 推荐实践

- 开发阶段优先 `local_only`
- 远程训练或协作阶段优先 `local_cache_and_remote_persist`
- 不建议直接把资源散落到项目目录各处
- 当项目使用自定义脚本、动态库或数据文件时，优先放入 `resources/` 的标准子目录
