# HT-EXP Refactor Usage Guide

## 1. What changed

This refactor moves the project onto a Ray-native execution model:

- RL training is handled by RLlib.
- The service layer is now a long-running task server.
- Each JSON config is treated as one Ray-managed job.
- Jobs support a lifecycle: `submit`, `status`, `interrupt`, `resume`, `cancel`, `delete`.
- The old duplicated compute-graph implementations were collapsed into one implementation.
- A new multi-satellite compute-graph environment is available for faster internal propagation.
- RL environments are now decoupled from simulator implementations through an abstract simulation backend interface.
- Environment modules now live under `src/envs/`.
- Runtime configuration now supports extensible config processors, task handlers, and environment wrappers.
- Runtime configuration now supports remote workspace extensions that can be imported dynamically.
- Tests were reorganized under `tests/` and now validate interfaces and lifecycle behavior directly.

## 2. Main modules

- `src/http_service.py`
  Continuous FastAPI service entry. This is the external server interface.

- `src/service/ray_job_manager.py`
  Ray actor based job manager and job runtime. This is the task lifecycle backend.

- `src/entry_service.py`
  Single-request execution path used by synchronous service mode and internal task runtime helpers.

- `src/engine/training_coordinator.py`
  RLlib-backed training coordinator.

- `src/impl/rllib_rl.py`
  RLlib algorithm adapter.

- `src/engine/compute_graph.py`
  The only compute graph implementation kept after cleanup.

- `src/envs/ob_gym_multi_satellite.py`
  Contains:
  - `MultiAgentOrbitalSatelliteEnv`: sequential baseline environment
  - `MultiAgentOrbitalSatelliteGraphEnv`: compute-graph environment with parallel propagation nodes

- `src/envs/interfaces.py`
  Defines the simulation abstraction used by RL environments.

- `src/envs/satellite_backends.py`
  Default orbital simulation backend implementation and backend loader.

- `src/config_runtime.py`
  Shared runtime config preparation, config reference expansion, and AnyModule-based component loading.

- `src/config_processors.py`
  Built-in config processors, including template merge support.

- `src/service/task_handlers.py`
  Default task handlers for synchronous service execution and managed Ray jobs.

- `src/runtime_extensions.py`
  Remote workspace materialization, local import activation, and runtime environment helpers.

## 3. Environment setup

Recommended environment:

```bash
conda activate marl_ray_310
```

Important dependencies added for this refactor:

- `ray`
- `ray[rllib]`
- `dm-tree`
- `pyarrow`
- `lz4`
- `fastapi`
- `uvicorn`
- `httpx`
- `pytest-cov`

## 4. Running the service

Start the persistent server:

```bash
/opt/conda/envs/marl_ray_310/bin/python -m uvicorn src.http_service:app --host 0.0.0.0 --port 8000
```

### Health check

```bash
curl http://127.0.0.1:8000/health
```

Detailed HTTP API documentation with JSON examples:

- `docs/http_api_guide.md`

## 5. Job lifecycle API

### Submit a job

Generic:

```bash
curl -X POST http://127.0.0.1:8000/jobs/submit \
  -H 'Content-Type: application/json' \
  -d @job.json
```

Task-specific shortcuts:

- `POST /train/async`
- `POST /train-and-evaluate`
- `POST /evaluate`
- `POST /run`

### Query status

```bash
curl http://127.0.0.1:8000/jobs/<job_id>
```

### Query result

```bash
curl http://127.0.0.1:8000/jobs/<job_id>/result
```

### Query logs

```bash
curl http://127.0.0.1:8000/jobs/<job_id>/logs
```

### Interrupt a running train job

```bash
curl -X POST http://127.0.0.1:8000/jobs/<job_id>/interrupt
```

### Resume a paused job

```bash
curl -X POST http://127.0.0.1:8000/jobs/<job_id>/resume
```

### Cancel a job

```bash
curl -X POST http://127.0.0.1:8000/jobs/<job_id>/cancel
```

### Delete a job record

```bash
curl -X DELETE http://127.0.0.1:8000/jobs/<job_id>
```

## 6. Running on a remote Ray cluster

Set `ray.address` in your JSON config:

```json
{
  "ray": {
    "address": "ray://<head-node>:10001",
    "remote": {
      "num_cpus_per_task": 2,
      "num_gpus_per_task": 0
    }
  }
}
```

Notes:

- The service process can stay local while jobs are scheduled remotely by Ray.
- Cluster nodes should use a compatible Python environment with the same project dependencies.
- For local development, keep `ray.address: null`.

## 7. Multi-satellite training

New multi-satellite compute-graph config:

- `configs/environment/mul_env_satellite_graph.yaml`

The satellite environments also support:

- `environment.simulation_backend`
  selects the simulator implementation used by the RL environment.

Minimal CLI training example:

```bash
/opt/conda/envs/marl_ray_310/bin/python src/entry.py \
  environment=mul_env_satellite_graph \
  training=multi_agent \
  ray.address=null \
  task=train \
  training.total_timesteps=64 \
  training.n_envs=2 \
  training.n_steps=8 \
  training.batch_size=16 \
  training.n_epochs=1 \
  training.checkpoint_dir=./checkpoints/rllib_sat_graph_smoke \
  training.tensorboard_log=null \
  training.rllib.num_env_runners=2 \
  training.rllib.num_envs_per_env_runner=1 \
  training.rllib.train_batch_size=16 \
  training.rllib.minibatch_size=16 \
  training.rllib.rollout_fragment_length=8 \
  environment.max_episode_steps=4 \
  environment.have_sun=false \
  environment.orbital_config.drag.enabled=false \
  environment.orbital_config.radiation.enabled=false \
  environment.initial_state_mode=fixed
```

This command was executed successfully in the refactored codebase and produced:

- checkpoint directory: `checkpoints/rllib_sat_graph_smoke/model.zip`

## 8. Extensible config architecture

The runtime now supports three extension points without changing the main execution code:

- `config_processors`
  preprocess the config before execution

- `environment.wrappers`
  wrap the environment instance after construction

- `service.task_handlers` and `service.managed_job_handlers`
  dispatch task execution by configuration instead of hardcoded `if/else`

Default component definitions are in:

- `configs/components/default.yaml`

Example template processor:

- `configs/processors/enable_reward_scale_wrapper.yaml`

Example template file:

- `configs/templates/environment/reward_scale_wrapper.yaml`

Typical pattern for new features:

1. Add a new implementation module, such as a wrapper or task handler.
2. Add a template config file that describes how to use it.
3. Add a processor config if the feature should be injected through template merging.
4. Reference that processor or component in the runtime config.

This keeps the main orchestration path closed to modification and open to extension.

## 9. Remote workspace extensions

You can attach a remote workspace to one request by adding:

```json
{
  "runtime_extensions": {
    "workspaces": [
      {
        "name": "remote_workspace",
        "uri": "https://files.example.com/workspaces/my_env.zip",
        "format": "zip",
        "python_paths": ["."],
        "add_to_pythonpath": true,
        "runtime_env": {
          "py_modules": true
        }
      }
    ]
  }
}
```

Behavior:

- the workspace archive is downloaded and cached locally
- the extracted python path is added to the current process import path
- `AnyModule` can immediately import modules from that workspace
- synchronous Ray execution gets the workspace through `ray.init(..., runtime_env=...)`
- managed Ray jobs receive the extension metadata and re-materialize it inside env construction

Directory mode through HTTP file server is also supported:

```json
{
  "runtime_extensions": {
    "workspaces": [
      {
        "name": "custom_runtime_workspace",
        "uri": "http://192.168.99.240:8088",
        "remote_path": "workspaces/custom_runtime_bundle",
        "format": "http_directory",
        "python_paths": ["."],
        "add_to_pythonpath": true,
        "runtime_env": {
          "working_dir": true,
          "py_modules": false
        }
      }
    ]
  }
}
```

Notes:

- `format: "zip"` is still suitable for pure Python extension bundles
- `format: "http_directory"` is better when the workspace contains Python code plus resource files such as `.dll`, `.so`, `.exe`, templates, lookup tables, or simulator assets
- with `runtime_env.working_dir = true`, the workspace root is pushed to Ray as `working_dir`, while the project source code is still kept available through `py_modules`
- managed Ray jobs do not push the local materialized directory back into actor-level `runtime_env`; instead, the actor re-materializes the workspace from request metadata to stay compatible with Ray's runtime_env restrictions

Current integration coverage:

- tests cover zip-based remote workspaces
- tests cover HTTP file-server directory workspaces
- tests verify `AnyModule` import, sync training, managed-job training, file-server upload/download, and resource files bundled alongside Python code

Practical recommendation:

- if the workspace is Python-only, zip is still the simplest packaging format
- if the workspace must ship extra resource files, prefer an HTTP file-server directory plus `format: "http_directory"`
- keep the Python package root directly under the workspace root

## 10. Parallelism model

There are now two levels of parallelism:

### Ray-level parallelism

- controlled by `training.rllib.num_env_runners`
- controlled by `training.rllib.num_envs_per_env_runner`
- used for multi-environment training

### Environment-internal parallelism

- used by `MultiAgentOrbitalSatelliteGraphEnv`
- satellite propagation is split into parallel compute-graph nodes
- controlled by `environment.propagation_workers`

For custom simulation implementations:

- implement the interface in `src/envs/interfaces.py`
- point `environment.simulation_backend` to your backend class
- keep the RL environment unchanged

## 11. Testing

Automated tests now live under `tests/`.

Main test coverage:

- `tests/test_compute_graph.py`
  compute graph execution and satellite graph-env consistency

- `tests/test_job_lifecycle.py`
  submit, interrupt, resume, cancel-capable train lifecycle

- `tests/test_http_service.py`
  full HTTP service interface behavior, including submit, sync train, async train, evaluate, run, logs, frames, delete

- `tests/test_config_extensibility.py`
  config processors, wrapper injection, and custom task handlers

- `tests/test_remote_extensions.py`
  remote workspace download, AnyModule import, sync run path, and managed-job run path

- `tests/test_satellite_smoke.py`
  minimal PPO smoke training on the new multi-satellite graph environment

Run all tests:

```bash
/opt/conda/envs/marl_ray_310/bin/python -m pytest tests -q
```

## 12. Practical guidance

For development:

- use `ray.address=null`
- use `mul_env_satellite_graph`
- keep `num_env_runners` small first

For cluster execution:

- point `ray.address` to the remote head node
- scale `num_env_runners`
- size `ray.remote.num_cpus_per_task` and `num_gpus_per_task` per job

For service mode:

- prefer `/jobs/submit` or `/train/async`
- use `/interrupt` and `/resume` only for long-running training jobs
- use `/run` and `/evaluate` as fire-and-track jobs, not blocking requests

## 11. Compute graph docs

Internal implementation document:

- [docs/compute_graph_implementation.md](/workspace/RayRL_2/HT-EXP/docs/compute_graph_implementation.md)

Environment authoring manual:

- [docs/compute_graph_user_manual.md](/workspace/RayRL_2/HT-EXP/docs/compute_graph_user_manual.md)
