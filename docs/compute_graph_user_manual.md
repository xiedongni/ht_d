# Compute Graph User Manual

## 1. What you need to write

You only need to write:

- a normal environment class
- annotated methods that describe the step pipeline

You do not need to:

- instantiate `ComputeGraph`
- compile the graph manually
- call `graph.execute()` manually

If your environment contains compute-graph annotations, the runtime will use the proxy environment automatically.

If the environment also depends on a simulator, the environment should depend on an abstract backend interface instead of importing simulator classes directly.

## 2. Runtime rule

If the environment class has annotated graph methods, or config sets:

```yaml
use_compute_graph_proxy: true
```

then the environment is executed through `ProxyEnv`.

## 3. Minimal structure

A graph-enabled environment usually contains:

1. one input node
2. several compute nodes
3. one output node

Typical structure:

```python
from src.compute_graph import input_node, compute_node, map_node, reduce_node, output_node


class MyEnv:
    @input_node(outputs=["action_data", "env_state"])
    def _start(self, action, env_state=None):
        ...

    @compute_node(inputs=["action_data", "env_state"], outputs=["tasks"])
    def _build_tasks(self, action_data, env_state):
        ...

    @map_node(
        collection="tasks",
        outputs=["local_updates"],
        parallel_degree_attr="worker_count",
        merge_mode="dict",
    )
    def _run_local_task(self, tasks, tasks_key):
        ...

    @reduce_node(inputs=["local_updates", "env_state"], outputs=["merged_state"])
    def _merge_updates(self, local_updates, env_state):
        ...

    @output_node(
        inputs=["merged_state"],
        outputs=["observation", "reward", "terminated", "truncated", "info", "env_state"],
    )
    def _finish(self, merged_state):
        ...
```

## 4. Decorators

### `@input_node`

Use for the first node in one step.

Typical responsibilities:

- normalize action
- create step snapshot
- create payload collections

### `@compute_node`

Use for normal serial graph nodes.

Typical responsibilities:

- parse action
- compute global context
- prepare collections
- post-process merged results

### `@map_node`

Use for dynamic parallel work.

Best choice when:

- number of agents is unknown at coding time
- same logic applies to many similar items
- each item can be processed independently in one phase

The collection may be:

- a `list`
- a `dict`

If it is a dict, the node receives the key automatically via:

- `<collection_name>_key`

Example:

```python
@map_node(
    collection="agent_tasks",
    outputs=["agent_state_map"],
    merge_mode="dict",
    parallel_degree_attr="propagation_workers",
)
def _propagate_agent(self, agent_tasks, agent_tasks_key):
    agent_name = agent_tasks_key
    task = agent_tasks
    next_state = self.propagate(task["state"])
    return {"agent_state_map": next_state}
```

### `@reduce_node`

Use after `map_node` to merge local outputs into one global structure.

Example:

```python
@reduce_node(inputs=["agent_state_map", "env_state"], outputs=["next_state"])
def _merge_state(self, agent_state_map, env_state):
    ...
```

### `@output_node`

Use to build final Gym-compatible outputs.

Recommended outputs:

- `observation`
- `reward`
- `terminated`
- `truncated`
- `info`
- `env_state`

## 5. Recommended design pattern

The safest pattern is:

1. create immutable snapshot for current step
2. build a task collection
3. run local tasks in parallel
4. merge local outputs
5. update global state once
6. emit final outputs

Do not let mapped nodes directly mutate shared state.

Instead:

- mapped nodes should return local results
- reduce nodes should merge them

## 6. Dynamic agent count pattern

This is the recommended way to support unknown numbers of agents:

### Step 1: build a keyed task dictionary

```python
@compute_node(inputs=["env_state"], outputs=["agent_tasks"])
def _build_agent_tasks(self, env_state):
    tasks = {}
    for agent_name, state in env_state["agents"].items():
        tasks[agent_name] = {"state": state}
    return {"agent_tasks": tasks}
```

### Step 2: map over the dictionary

```python
@map_node(collection="agent_tasks", outputs=["agent_result_map"], merge_mode="dict")
def _run_agent(self, agent_tasks, agent_tasks_key):
    return {"agent_result_map": self.compute_agent(agent_tasks_key, agent_tasks)}
```

### Step 3: reduce the result

```python
@reduce_node(inputs=["agent_result_map"], outputs=["merged"])
def _merge(self, agent_result_map):
    return {"merged": agent_result_map}
```

This pattern avoids hard-coded `agent_0`, `agent_1`, `agent_2` nodes.

## 7. Optional node controls

### `parallel_degree`

Fixed parallelism:

```python
@map_node(collection="tasks", outputs=["x"], parallel_degree=4)
```

### `parallel_degree_attr`

Read parallelism from environment instance:

```python
@map_node(collection="tasks", outputs=["x"], parallel_degree_attr="worker_count")
```

### `condition`

Skip node execution if a condition is false:

```python
@compute_node(inputs=["env_state"], outputs=["sun_data"], condition="have_sun")
def _compute_sun(self, env_state):
    ...
```

## 8. Multi-agent training notes

If you train one agent and script the others:

- keep `multi_agent_env: true`
- set `training_agent_key`
- optionally provide `agents`

The proxy will:

- construct the full action dictionary
- run the graph on the full environment
- return only the training agent’s observation and reward to the trainer

If you use full multi-agent RLlib training:

- keep the environment multi-agent
- do not rely on single-agent projection
- the proxy will return the full dict interface

## 9. Example from this project

Reference environment:

- [src/envs/ob_gym_multi_satellite.py](/workspace/RayRL_2/HT-EXP/src/envs/ob_gym_multi_satellite.py)

Reference config:

- [configs/environment/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/environment/mul_env_satellite_graph.yaml)

In this environment:

- `_prepare_propagation_tasks` builds a dynamic task dictionary
- `_propagate_one` is a `map_node`
- `_merge_propagation_results` is a `reduce_node`

This is the recommended pattern for uncertain numbers of satellites.

## 10. Common mistakes

### Mistake: one node per agent

Do not write:

- `_propagate_red_0`
- `_propagate_red_1`
- `_propagate_blue_0`

Use `map_node` instead.

### Mistake: mutating shared state inside mapped nodes

Do not mutate the global env state from parallel nodes.

Return local outputs and merge them later.

### Mistake: manually calling `ComputeGraph.execute()`

Do not do this in normal environment code.

Let the proxy execute the graph.

## 11. Debugging tips

If graph execution is not used:

- check whether your methods actually have decorators
- check whether config enables `use_compute_graph_proxy`
- inspect `ProxyEnv.compiled_graph_summary`

If a mapped node fails:

- reduce the environment to one small collection first
- validate that each mapped item is independent
- verify that outputs are JSON/pickle-safe if later used remotely
