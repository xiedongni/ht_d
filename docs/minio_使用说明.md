# 当前项目 MinIO 使用说明

本文基于仓库内现有配置与样例整理，目标是把当前项目实际在用的 MinIO 连接信息、浏览器操作方式，以及常见上传下载方法说明清楚。

## 1. 当前可用的 MinIO 信息

根据当前仓库里的 HTTP 样例、教程文档和实际连通性检查，当前这套 MinIO 的关键信息如下：

- S3 API 地址：`http://192.168.99.242:9000`
- MinIO Console 地址：`http://192.168.99.242:9001`
- 用户名 / Access Key：`htminioadmin`
- 密码 / Secret Key：`0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3`
- Region：`us-east-1`
- 常用 bucket：`ht-artifacts`

说明：

- `9000` 是对象存储 API 端口，主要给程序、CLI、SDK 使用。
- `9001` 是浏览器控制台端口，浏览器登录应访问这个端口。
- MinIO 的“用户名密码”在很多 SDK 配置里会写成 `access_key_id` 和 `secret_access_key`，本质上是同一组凭据。

## 2. 当前项目里 MinIO 是怎么用的

当前仓库里的主要 MinIO 用法有两类。

### 2.1 HTTP 教程样例

当前教程样例默认使用：

- bucket：`ht-artifacts`
- root_dir：`tutorial/http_quick_minio_train_eval`

对应样例文件：

- [http_tutorial_quick_minio_train.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/tutorial/http_tutorial_quick_minio_train.json)
- [http_tutorial_quick_minio_evaluate.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/tutorial/http_tutorial_quick_minio_evaluate.json)
- [query_evaluations_minio.json](/workspace/RayRL_2/HT-EXP/examples/http_examples/data/query_evaluations_minio.json)

典型对象路径会长这样：

```text
s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/...
```

例如模型、日志、评估结果、`artifact_index.json` 都会被上传到这个前缀下面。

### 2.2 stable_v2_demo 示例

`stable_v2_demo` 里也支持 MinIO，但它把 bucket 和密钥做成了环境变量，默认配置文件见：

- [minio_remote_242.yaml](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/configs/storages/minio_remote_242.yaml)

这个示例默认值里：

- endpoint：`http://192.168.99.242:9000`
- 默认 bucket：`satgame-data`
- 默认 root_dir：`demo/stable_v2_remote`

这套更适合项目化 CLI 使用；如果你只是直接跟当前 242 环境交互，优先参考上面的 `ht-artifacts` 样例更直观。

## 3. 浏览器里怎么用 MinIO

### 3.1 登录地址

浏览器打开：

```text
http://192.168.99.242:9001
```

登录信息：

- Username：`htminioadmin`
- Password：`0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3`

注意：

- 不要把浏览器入口写成 `http://192.168.99.242:9000`
- `9000` 是 S3 API 口，不是 Console 页面

### 3.2 浏览 bucket

登录后通常这样操作：

1. 在左侧或首页进入 `Object Browser`
2. 找到 bucket `ht-artifacts`
3. 进入目录 `tutorial/http_quick_minio_train_eval/`
4. 再进入 `jobs/`
5. 按 `job_id` 查看模型、日志、评估结果等文件

### 3.3 用浏览器上传文件

推荐操作：

1. 登录 `MinIO Console`
2. 进入目标 bucket，例如 `ht-artifacts`
3. 进入目标目录，例如 `tutorial/manual_uploads/`
4. 点击页面里的 `Upload` 或 `Upload File`
5. 选择本地文件并确认上传

如果目标目录还不存在，通常可以先进入 bucket 后直接上传，或者先创建需要的前缀路径。

### 3.4 用浏览器下载文件

常见方式：

1. 登录 `MinIO Console`
2. 进入 bucket 和对象所在目录
3. 选中目标文件
4. 点击 `Download`

如果是模型目录、日志目录这类一整个前缀，而不是单个文件，通常更适合用命令行递归下载。

## 4. 命令行上传下载

如果你不想用浏览器，推荐两种命令行方式：

- `mc`，MinIO 官方客户端
- `aws cli`，把 MinIO 当成 S3 兼容服务使用

当前这个仓库环境里没有预装 `mc` 或 `aws`，下面命令是可用写法示例，前提是你本机或服务器已安装相应工具。

### 4.1 用 mc 上传下载

先配置别名：

```bash
mc alias set htminio http://192.168.99.242:9000 htminioadmin 0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3
```

列出 bucket：

```bash
mc ls htminio
```

查看 `ht-artifacts` 下的对象：

```bash
mc ls htminio/ht-artifacts
```

上传单个文件：

```bash
mc cp ./local-file.txt htminio/ht-artifacts/tutorial/manual_uploads/local-file.txt
```

上传整个目录：

```bash
mc cp --recursive ./mydir htminio/ht-artifacts/tutorial/manual_uploads/mydir
```

下载单个文件：

```bash
mc cp htminio/ht-artifacts/tutorial/manual_uploads/local-file.txt ./
```

递归下载整个目录：

```bash
mc cp --recursive htminio/ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id> ./downloaded-job
```

删除文件：

```bash
mc rm htminio/ht-artifacts/tutorial/manual_uploads/local-file.txt
```

### 4.2 用 aws cli 上传下载

先设置环境变量：

```bash
export AWS_ACCESS_KEY_ID=htminioadmin
export AWS_SECRET_ACCESS_KEY=0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3
export AWS_DEFAULT_REGION=us-east-1
```

查看 bucket 列表：

```bash
aws --endpoint-url http://192.168.99.242:9000 s3 ls
```

查看 bucket 内目录：

```bash
aws --endpoint-url http://192.168.99.242:9000 s3 ls s3://ht-artifacts/tutorial/http_quick_minio_train_eval/
```

上传单个文件：

```bash
aws --endpoint-url http://192.168.99.242:9000 s3 cp ./local-file.txt s3://ht-artifacts/tutorial/manual_uploads/local-file.txt
```

上传整个目录：

```bash
aws --endpoint-url http://192.168.99.242:9000 s3 cp ./mydir s3://ht-artifacts/tutorial/manual_uploads/mydir/ --recursive
```

下载单个文件：

```bash
aws --endpoint-url http://192.168.99.242:9000 s3 cp s3://ht-artifacts/tutorial/manual_uploads/local-file.txt ./
```

下载整个目录：

```bash
aws --endpoint-url http://192.168.99.242:9000 s3 cp s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/ ./downloaded-job/ --recursive
```

## 5. 在当前项目配置里怎么写 MinIO

如果你要在 HTTP 请求 JSON 里直接写 MinIO 存储配置，可以按当前项目样例这样写：

```json
"storage": {
  "enabled": true,
  "backend": "minio",
  "bucket": "ht-artifacts",
  "root_dir": "tutorial/http_quick_minio_train_eval",
  "local_cache_dir": "/tmp/rayrl-minio/tutorial_http_quick_minio_train_eval",
  "s3": {
    "endpoint_url": "http://192.168.99.242:9000",
    "access_key_id": "htminioadmin",
    "secret_access_key": "0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3",
    "region_name": "us-east-1",
    "addressing_style": "path",
    "verify_ssl": false
  }
}
```

含义如下：

- `backend: minio`
  使用 MinIO 作为对象存储
- `bucket: ht-artifacts`
  指定对象存储桶
- `root_dir`
  指定当前任务在 bucket 下的根目录前缀
- `local_cache_dir`
  本地缓存目录，任务执行中通常会先落本地再上传
- `endpoint_url`
  MinIO 的 API 地址
- `access_key_id` / `secret_access_key`
  登录凭据
- `addressing_style: path`
  当前项目按路径风格访问对象存储
- `verify_ssl: false`
  当前使用的是 HTTP，不做 SSL 校验

## 6. 常见下载场景

### 6.1 下载某次训练出来的模型

如果你已经知道某个模型路径，例如：

```text
s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/train/checkpoints/model.zip
```

可以直接下载：

```bash
aws --endpoint-url http://192.168.99.242:9000 \
  s3 cp \
  s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/train/checkpoints/model.zip \
  ./model.zip
```

或者：

```bash
mc cp \
  htminio/ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/train/checkpoints/model.zip \
  ./model.zip
```

### 6.2 下载某次评估结果

评估结果常见路径：

```text
s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/evaluate/evaluation/evaluation_results.json
```

下载命令：

```bash
aws --endpoint-url http://192.168.99.242:9000 \
  s3 cp \
  s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/evaluate/evaluation/evaluation_results.json \
  ./evaluation_results.json
```

### 6.3 下载整次任务的所有产物

如果你希望把某个 `job_id` 下面的模型、日志、评估结果全部拉下来，推荐递归复制：

```bash
aws --endpoint-url http://192.168.99.242:9000 \
  s3 cp \
  s3://ht-artifacts/tutorial/http_quick_minio_train_eval/jobs/<job_id>/ \
  ./job_artifacts/ \
  --recursive
```

## 7. 常见问题

### 7.1 浏览器打不开对象列表

先确认访问的是：

```text
http://192.168.99.242:9001
```

不是 `9000`。

### 7.2 为什么 `9000` 打开不是正常页面

因为 `9000` 是 S3 API 端口，不是给人直接操作的控制台页面。

### 7.3 为什么有的是 `s3://...`，有的是 `http://...`

两者只是不同表示形式：

- `s3://bucket/key` 更适合程序配置
- `http://...` 往往是对象直链或预签名下载链接

当前项目里很多训练和评估结果在内部会先记录 `s3://...`，然后再按需要改写成可下载 URL。

### 7.4 上传目录时为什么只上传了一个空目录或失败

因为对象存储本质上没有真正的“目录”，只有 key 前缀。上传目录时要用递归参数：

- `mc cp --recursive`
- `aws s3 cp --recursive`

## 8. 推荐的最小操作路径

如果你现在只想最快验证这套 MinIO 是否能用，推荐按下面顺序：

1. 浏览器打开 `http://192.168.99.242:9001`
2. 用 `htminioadmin / 0UQWhvEoAacrZFW6nZopZ3stuMoW2Yq3` 登录
3. 进入 bucket `ht-artifacts`
4. 查看 `tutorial/http_quick_minio_train_eval/jobs/`
5. 如果要手工上传一个测试文件，上传到 `tutorial/manual_uploads/`
6. 如果要程序化上传下载，使用 `mc` 或 `aws cli` 对接 `http://192.168.99.242:9000`

这样就能覆盖当前项目里最常见的 MinIO 使用场景。
