# 内部接口契约

## 1. Project Service

### `open_project`

输入：

- `project_dir`

输出至少包含：

- `root_dir`
- `config_dir`
- `experiments_dir`
- `system_config_path`

## 2. Config Service

### `validate_experiment`

输出：

- `valid`
- `warnings`
- `errors`

### `render_experiment`

输出：

- `submitted_config`
- `effective_config`
- `resolved_runtime`
- `artifact_plan`
- `bundle_preview`

补充说明：

- `submitted_config` 当前会自动包含 `runtime_extensions.workspaces`
- `effective_config` 当前会包含路径解析后的绝对路径

## 3. Runtime Service

### `preview_bundle`

输出：

- `workspace_root`
- `python_sources`
- `native_assets`
- `data_assets`
- `runtime_env_plan`
- `workspace_descriptor`

## 4. Execution Service

### `submit_experiment`

输出：

- `job_id`
- `task`
- `status`
- `submitted_config`
- `effective_config`
- `resolved_runtime`
- `artifact_plan`
- `warnings`

### `query_job`

输出：

- `job_id`
- `status`
- `message`
- `metadata`

### `list_jobs`

输出：

- `items`
- `total`

### `get_job_logs`

输出：

- `job_id`
- `lines`

### `get_job_result`

输出：

- `job_id`
- `status`
- `result`
- `artifacts`

## 5. Artifact Service

### `build_artifact_plan`

输出：

- `policy`
- `local_paths`
- `remote_paths`
- `storage`

## 6. Hook Service

### `dispatch_event`

输入：

- `event.name`
- `event.job_id`
- `event.timestamp`
- `event.payload`
