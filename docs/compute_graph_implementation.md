# Compute Graph Implementation

## 1. Goal

The compute graph is designed to solve one specific problem:

- environment authors should write environment logic
- they should only annotate functions that are safe to parallelize
- they should not manually call graph compilation or graph execution
- execution should be handled by a proxy environment automatically

This is now implemented by:

- [src/engine/compute_graph.py](/workspace/RayRL_2/HT-EXP/src/engine/compute_graph.py)
- [src/engine/rllib_env.py](/workspace/RayRL_2/HT-EXP/src/engine/rllib_env.py)

## 2. Main components

### `ComputeGraph`

Responsible for:

- scanning annotated methods from an environment
- building a DAG from declared inputs and outputs
- executing nodes in topological order
- expanding dynamic collections for `map` execution
- merging mapped outputs back to lists or dictionaries

### `ProxyEnv`

Responsible for:

- instantiating the real environment
- detecting whether compute-graph execution is available
- compiling the graph once
- executing the graph on every `step`
- handling single-agent projection for training
- handling multi-agent full-dict mode for RLlib multi-agent training

### RLlib adapters

`src/engine/rllib_env.py` now auto-selects `ProxyEnv` when the target environment has compute-graph annotations, or when `use_compute_graph_proxy: true` is set in config.

This means:

- the user config still points to the real environment class
- the proxy is injected automatically by the runtime

## 3. Execution model

The graph supports three practical node styles:

### input node

Creates the initial values for one step.

Typical usage:

- normalize action
- create `env_state` snapshot
- create working payloads

### compute node

Regular step in the DAG.

Typical usage:

- parse action
- build task collections
- merge state deltas
- compute reward

### output node

Produces final Gym-compatible outputs.

Typical usage:

- `observation`
- `reward`
- `terminated`
- `truncated`
- `info`

## 4. Dynamic parallelism

The main improvement in this iteration is dynamic fan-out.

Instead of writing one node per agent:

- `propagate_red_0`
- `propagate_red_1`
- `propagate_blue_0`

the environment defines:

- one task-preparation node
- one `map` node
- one reduce/merge node

### Collection expansion

If a node is declared as a `map` node:

- the collection can be a `list`
- or a `dict`

For `dict` collections:

- keys are preserved
- outputs can be merged back as a dictionary using `merge_mode="dict"`

This is what makes the graph work for unknown numbers of agents.

## 5. Current map/reduce semantics

### `map_node`

Expands one collection into many parallel invocations.

Each invocation receives:

- the mapped item itself
- `<collection_name>_key`
- `map_key`

### merge modes

Supported merge modes:

- `list`
  outputs are collected as a list

- `dict`
  outputs are collected as a dictionary keyed by the original collection key

### `reduce_node`

Runs after `map_node` and merges the parallel outputs into graph-level state.

Typical usage:

- split agent states into red/blue groups
- merge local reward terms into global reward dicts
- update global state after all local patches are ready

## 6. Why the proxy layer matters

Without the proxy layer, environment authors would have to:

- instantiate `ComputeGraph`
- compile graph manually
- call `execute()` manually
- handle single-agent and multi-agent projection manually

This is exactly what the refactor removes.

Now the environment only defines:

- reset logic
- domain functions
- annotated graph nodes

The proxy handles execution.

## 7. Current design constraints

The compute graph works best when parallel nodes:

- read from immutable step snapshots
- return deltas or partial results
- do not mutate shared state directly

The intended pattern is:

1. create a snapshot
2. fan out local work with `map`
3. merge local results with `reduce`
4. commit one global update

This keeps parallel execution deterministic and testable.

## 8. Additional practical features already added

- automatic proxy selection from annotations
- single-agent training projection in proxy mode
- multi-agent full-dict execution in proxy mode
- conditional node execution through `condition=...`
- runtime-controlled parallel degree through `parallel_degree_attr=...`
- graph compilation summary on the proxy instance

## 9. Recommended future extensions

The next useful capabilities would be:

- pairwise map for agent-agent interaction tasks
- neighborhood map for sparse interaction graphs
- backend abstraction for thread/process/Ray task execution
- edge schema validation
- node-level tracing and profiling
- checkpoint-at-barrier support inside one step
