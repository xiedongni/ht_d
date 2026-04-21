# HTTP JSON Cases

`tests/test_http_json_cases.py` 会自动扫描 `tests/http_cases/cases/*.json` 并逐个执行。

支持两种运行模式：

- 内置模式
  - 默认行为
  - 测试内启动一个本地 HTTP 服务，并对 NFS 接口做可控 mock
- 真实服务模式
  - 设置环境变量 `RAYRL_HTTP_BASE_URL`
  - 测试直接请求外部已启动服务，不再启动内置服务

## 文件组织

- `templates/payloads/*.json`
  - 复用请求配置模板
- `cases/*.json`
  - 具体测试用例

## 模板继承

任意 JSON 对象都可以用 `"template"` 引用另一个 JSON 文件。

```json
{
  "template": "../templates/payloads/tiny_train_base.json",
  "training": {
    "checkpoint_dir": "{{ tmp_dir }}/demo/checkpoints"
  }
}
```

合并规则：

- 字典递归合并
- 标量直接覆盖
- 列表整体覆盖

## 变量渲染

支持 `{{ variable }}` 和 `{{ nested.path }}`。

内置上下文示例：

- `{{ tmp_dir }}`
- `{{ browse_root }}`
- `{{ base_url }}`
- `{{ file_server_base_url }}`
- `{{ file_server_root }}`
- `{{ remote_workspace_remote_path }}`
- `{{ remote_workspace_storage_root }}`
- `{{ job_id }}`
- `{{ model_path }}`

`job_id`、`model_path` 这类变量通常通过 `capture` 从前一步响应中提取。

## Step 结构

### request

```json
{
  "action": "request",
  "request": {
    "method": "POST",
    "path": "/train",
    "json": {
      "template": "../templates/payloads/tiny_train_base.json"
    },
    "timeout": 120
  },
  "expect": {
    "status_code": 200,
    "json_equals": {
      "success": true
    },
    "exists": [
      "data.result.checkpoint_path"
    ]
  },
  "capture": {
    "model_path": "data.result.checkpoint_path"
  }
}
```

### poll

```json
{
  "action": "poll",
  "request": {
    "method": "GET",
    "path": "/jobs/{{ job_id }}"
  },
  "until": {
    "path": "data.status",
    "in": ["running", "succeeded"]
  },
  "timeout": 120,
  "interval": 0.2
}
```

### 其它 action

- `sleep`
- `assert_path_exists`
- `request_expect_error`

### 条件执行

每个 step 都可以加 `when`，为假时跳过该 step。

```json
{
  "when": "{{ using_embedded_service }}",
  "action": "request",
  "request": {
    "method": "POST",
    "path": "/files/mount-nfs"
  }
}
```

### 预期请求异常

可用于模拟客户端超时、主动断开连接等场景。

```json
{
  "action": "request_expect_error",
  "request": {
    "method": "POST",
    "path": "/evaluate",
    "timeout": 0.2,
    "json": {
      "config": ""
    }
  },
  "expect_error": {
    "type": "ReadTimeout"
  }
}
```

## expect 支持

- `status_code`
- `json_equals`
- `json_in`
- `json_gte`
- `exists`
- `absent`
- `text_contains`
- `expect_error.type`
- `expect_error.message_contains`

JSON 路径使用点分隔格式，例如：

- `data.status`
- `data.items.0.jobId`
- `detail.type`

## 真实服务运行

```bash
export RAYRL_HTTP_BASE_URL=http://127.0.0.1:18083
pytest -q tests/test_http_json_cases.py
```

推荐把这个模式只用于“本地启动的 HTTP 服务”联调，而不是默认指向共享远端服务。

如果还要顺带验证远程 Ray 集群，推荐额外设置：

```bash
export RAYEXP_REMOTE_RAY_ADDRESS=ray://192.168.99.242:10001
```

这样测试链路保持为“本地 HTTP 服务 + 可选远程 Ray 集群”，避免因为远端 HTTP 部署版本滞后而干扰当前工作区代码验证。

真实服务模式下，NFS 用例会自动降级为“查询接口可用”校验，不强制要求当前机器必须已经挂载某个特定 NFS。

另外，测试夹具会自动启动一个本地 HTTP file server，并预上传一个包含以下内容的自定义 workspace：

- `remote_pkg`：自定义环境模块
- `vendor_lib`：第三方 Python 源码包示例
- `tools/echo_tool.exe`：通过 `bash` 调用的脚本资源
- `native/demo.dll`：二进制资源占位文件

对应的 JSON case `remote_workspace_http_storage_train.json` 会通过 HTTP 接口验证：

- `runtime_extensions.workspaces[].format = "http_directory"`
- workspace 从 file server 目录物化
- 训练任务可导入 workspace 内 Python 包
- 环境可读取 `dll/exe` 类资源文件
- 训练产物和 artifact index 可写回同一个 file server

另外，`evaluate_client_disconnect.json` 会在内置模式下模拟：

- 客户端对 `/evaluate` 发起请求
- 请求在服务端返回前先超时断开
- 随后再次请求 `/jobs` 和 `/health`
- 验证 HTTP 服务没有被这个断开的请求卡死
