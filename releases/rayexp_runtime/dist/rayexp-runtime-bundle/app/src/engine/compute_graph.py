from __future__ import annotations

import copy
import inspect
import importlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import gymnasium as gym
import numpy as np
import networkx as nx

from src.engine.auto_config import AnyModule
from src.util.mult_env_proxy import MultiAgent


class NodeType(str, Enum):
    INPUT = "input"
    COMPUTE = "compute"
    OUTPUT = "output"


@dataclass
class ComputeNode:
    name: str
    node_type: NodeType
    func: Callable[..., Any]
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    parallel_degree: int = 1
    map_input: Optional[str] = None
    merge_mode: str = "list"
    condition: Optional[Any] = None
    ray_remote_args: Dict[str, Any] = field(default_factory=dict)
    signature_params: Tuple[str, ...] = field(default_factory=tuple)
    accepts_kwargs: bool = False


class ComputeGraph:
    """A lightweight DAG executor for env-side compute pipelines."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = copy.deepcopy(config or {})
        self.graph = nx.DiGraph()
        self.nodes: Dict[str, ComputeNode] = {}
        self.execution_order: List[str] = []
        self._executor_cache: Dict[int, ThreadPoolExecutor] = {}
        self._ray_actor_cache: Dict[str, List[Any]] = {}

    def build_from_env(self, env: Any) -> None:
        self.graph.clear()
        self.nodes.clear()

        for attr_name in dir(env):
            attr = getattr(env, attr_name)
            if callable(attr) and hasattr(attr, "_compute_node_info"):
                node_info = getattr(attr, "_compute_node_info")
                self._add_node_from_info(attr_name, node_info, attr)

        self._build_dependencies()
        self._validate_graph()
        self.execution_order = list(nx.topological_sort(self.graph))

    def execute(self, initial_data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(initial_data)

        for node_name in self.execution_order:
            node = self.nodes[node_name]
            kwargs = self._build_call_kwargs(node, data)
            if not self._should_run(node, data):
                data.update(self._skipped_result(node))
                continue
            if node.map_input:
                result = self._execute_mapped_node(node, kwargs, data)
            elif self._should_use_ray_remote(node):
                result = self._execute_remote_node(node, kwargs)
            else:
                result = self._normalize_result(node, node.func(**kwargs))
            data.update(result)

        return data

    def _add_node_from_info(self, name: str, node_info: Dict[str, Any], func: Callable[..., Any]) -> None:
        signature_inputs = [
            param_name
            for param_name in inspect.signature(func).parameters
            if param_name not in {"self", "args", "kwargs"}
        ]
        explicit_inputs = list(node_info.get("inputs", []))
        node_type = NodeType(node_info.get("type", NodeType.COMPUTE.value))
        if node_type == NodeType.INPUT:
            inputs = explicit_inputs
        else:
            inputs = list(dict.fromkeys(explicit_inputs + signature_inputs))

        map_input = node_info.get("map_input")
        if map_input is None and node_info.get("reinput"):
            map_input = node_info.get("reinput_input")

        parallel_degree = int(node_info.get("parallel_degree", 1))
        parallel_degree_attr = node_info.get("parallel_degree_attr")
        if parallel_degree_attr and hasattr(func.__self__, parallel_degree_attr):
            parallel_degree = int(getattr(func.__self__, parallel_degree_attr))
        if node_info.get("reinput") and node_info.get("reinput_max_parallel"):
            parallel_degree = int(node_info["reinput_max_parallel"])

        ray_remote_args = dict(node_info.get("ray_remote_args", {}))
        ray_remote_args_attr = node_info.get("ray_remote_args_attr")
        if ray_remote_args_attr and hasattr(func.__self__, ray_remote_args_attr):
            dynamic_remote_args = getattr(func.__self__, ray_remote_args_attr)
            if dynamic_remote_args is None:
                dynamic_remote_args = {}
            if not isinstance(dynamic_remote_args, Mapping):
                raise TypeError(f"`{ray_remote_args_attr}` must resolve to a mapping, got {type(dynamic_remote_args)!r}")
            ray_remote_args.update(dict(dynamic_remote_args))

        signature = inspect.signature(func)
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()
        )

        node = ComputeNode(
            name=name,
            node_type=node_type,
            func=func,
            inputs=inputs,
            outputs=list(node_info.get("outputs", [])),
            parallel_degree=max(1, parallel_degree),
            map_input=map_input,
            merge_mode=str(node_info.get("merge_mode", "list")),
            condition=node_info.get("condition"),
            ray_remote_args=ray_remote_args,
            signature_params=tuple(signature.parameters.keys()),
            accepts_kwargs=accepts_kwargs,
        )
        self.nodes[name] = node
        self.graph.add_node(name, node=node)

    def _build_dependencies(self) -> None:
        for node_name, node in self.nodes.items():
            for input_name in node.inputs:
                if input_name in {"action", "env_state"}:
                    continue
                for other_name, other_node in self.nodes.items():
                    if other_name == node_name:
                        continue
                    if input_name in other_node.outputs:
                        self.graph.add_edge(other_name, node_name)
                        break

    def _validate_graph(self) -> None:
        if not self.nodes:
            raise ValueError("compute graph is empty")
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("compute graph must be a DAG")
        if not any(node.node_type == NodeType.INPUT for node in self.nodes.values()):
            raise ValueError("compute graph requires at least one input node")
        if not any(node.node_type == NodeType.OUTPUT for node in self.nodes.values()):
            raise ValueError("compute graph requires at least one output node")

    def _build_call_kwargs(self, node: ComputeNode, data: Dict[str, Any]) -> Dict[str, Any]:
        if node.accepts_kwargs:
            return dict(data)
        return {
            key: value
            for key, value in data.items()
            if key in node.signature_params
        }

    def _execute_mapped_node(self, node: ComputeNode, kwargs: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
        items = data.get(node.map_input or "", [])
        indexed_items = self._index_collection(items)
        if not indexed_items:
            if node.merge_mode == "dict":
                return {output: {} for output in node.outputs}
            return {output: [] for output in node.outputs}

        def run_one(indexed_item: Tuple[Any, Any]) -> Dict[str, Any]:
            map_key, item = indexed_item
            local_kwargs = dict(kwargs)
            local_kwargs[node.map_input] = item
            local_kwargs[f"{node.map_input}_key"] = map_key
            local_kwargs["map_key"] = map_key
            call_kwargs = self._build_call_kwargs(node, local_kwargs)
            return self._normalize_result(node, node.func(**call_kwargs))

        if self._should_use_ray_remote(node):
            results = self._execute_remote_mapped_node(node, indexed_items, kwargs)
        else:
            max_workers = min(max(1, node.parallel_degree), len(indexed_items))
            if max_workers <= 1:
                results = [run_one(item) for item in indexed_items]
            else:
                executor = self._executor_cache.get(max_workers)
                if executor is None:
                    executor = ThreadPoolExecutor(max_workers=max_workers)
                    self._executor_cache[max_workers] = executor
                results = list(executor.map(run_one, indexed_items))

        return self._merge_results(results, indexed_items, node.merge_mode)

    def _should_use_ray_remote(self, node: ComputeNode) -> bool:
        if not node.ray_remote_args:
            return False
        return bool(node.ray_remote_args.get("_enabled", True))

    def _execute_remote_mapped_node(
        self,
        node: ComputeNode,
        indexed_items: List[Tuple[Any, Any]],
        kwargs: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        max_workers = min(max(1, node.parallel_degree), len(indexed_items))
        chunked_items = self._chunk_indexed_items(indexed_items, max_workers)
        chunk_kwargs_batch = []
        for chunk in chunked_items:
            chunk_kwargs = []
            for map_key, item in chunk:
                local_kwargs = dict(kwargs)
                local_kwargs[node.map_input] = item
                local_kwargs[f"{node.map_input}_key"] = map_key
                local_kwargs["map_key"] = map_key
                chunk_kwargs.append(self._build_call_kwargs(node, local_kwargs))
            chunk_kwargs_batch.append(chunk_kwargs)

        if self._should_use_ray_actor_pool(node):
            raw_results = self._execute_actor_mapped_node(node, chunk_kwargs_batch)
        else:
            ray = self._ensure_ray_runtime(node)
            serialized_callable = self._serialize_callable(node.func)
            remote_fn = self._build_ray_callable(node, batched=True)
            refs = [remote_fn.remote(serialized_callable, chunk_kwargs) for chunk_kwargs in chunk_kwargs_batch]
            raw_results = ray.get(refs)
        return [
            self._normalize_result(node, result)
            for chunk_results in raw_results
            for result in chunk_results
        ]

    def _execute_remote_node(self, node: ComputeNode, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        ray = self._ensure_ray_runtime(node)
        remote_fn = self._build_ray_callable(node)
        result = ray.get(remote_fn.remote(self._serialize_callable(node.func), kwargs))
        return self._normalize_result(node, result)

    def _ensure_ray_runtime(self, node: ComputeNode):
        try:
            import ray
        except ImportError as exc:
            raise RuntimeError(
                f"Node `{node.name}` requested Ray remote execution but `ray` is not installed"
            ) from exc

        if ray.is_initialized():
            return ray

        init_kwargs = self._get_ray_init_kwargs(node)
        ray.init(**init_kwargs)
        return ray

    def _get_ray_init_kwargs(self, node: ComputeNode) -> Dict[str, Any]:
        ray_remote_args = node.ray_remote_args or {}
        init_kwargs: Dict[str, Any] = {"ignore_reinit_error": True}

        ray_config = self.config.get("ray", {}) if isinstance(self.config, Mapping) else {}
        if isinstance(ray_config, Mapping):
            address = ray_config.get("address")
            if address:
                init_kwargs["address"] = address
            runtime_env = ray_config.get("runtime_env")
            if runtime_env:
                init_kwargs["runtime_env"] = runtime_env
            namespace = ray_config.get("namespace")
            if namespace:
                init_kwargs["namespace"] = namespace

        node_init_kwargs = ray_remote_args.get("_init", {})
        if node_init_kwargs:
            if not isinstance(node_init_kwargs, Mapping):
                raise TypeError(f"Node `{node.name}` Ray init config must be a mapping")
            init_kwargs.update(dict(node_init_kwargs))

        return init_kwargs

    def _build_ray_callable(self, node: ComputeNode, *, batched: bool = False):
        ray = self._ensure_ray_runtime(node)
        remote_options = {
            key: value
            for key, value in (node.ray_remote_args or {}).items()
            if not str(key).startswith("_")
        }
        target = _execute_serialized_callable_batch if batched else _execute_serialized_callable
        return ray.remote(target).options(**remote_options)

    def _build_ray_actor_class(self, node: ComputeNode):
        ray = self._ensure_ray_runtime(node)
        actor_options = {
            key: value
            for key, value in (node.ray_remote_args or {}).items()
            if not str(key).startswith("_")
        }
        return ray.remote(_SerializedCallableActor).options(**actor_options)

    @staticmethod
    def _serialize_callable(func: Callable[..., Any]) -> bytes:
        try:
            import cloudpickle
        except ImportError as exc:
            raise RuntimeError("Ray remote compute-graph execution requires `cloudpickle`") from exc
        return cloudpickle.dumps(func)

    def _normalize_result(self, node: ComputeNode, result: Any) -> Dict[str, Any]:
        if result is None:
            return {}
        if isinstance(result, dict):
            return result
        if len(node.outputs) == 1:
            return {node.outputs[0]: result}
        raise TypeError(f"Node `{node.name}` must return a dict or declare exactly one output")

    def _merge_results(
        self,
        results: Iterable[Dict[str, Any]],
        indexed_items: Iterable[Tuple[Any, Any]],
        merge_mode: str,
    ) -> Dict[str, Any]:
        merged: Dict[str, Any] = {}
        item_keys = [item_key for item_key, _ in indexed_items]
        for result, item_key in zip(results, item_keys):
            for key, value in result.items():
                if merge_mode == "dict":
                    merged.setdefault(key, {})[item_key] = value
                else:
                    merged.setdefault(key, []).append(value)
        return merged

    def _index_collection(self, collection: Any) -> List[Tuple[Any, Any]]:
        if isinstance(collection, dict):
            return list(collection.items())
        if collection is None:
            return []
        return list(enumerate(list(collection)))

    def _should_use_ray_actor_pool(self, node: ComputeNode) -> bool:
        mode = str((node.ray_remote_args or {}).get("_mode", "tasks")).lower()
        return mode in {"actor", "actors", "actor_pool", "persistent_actor", "persistent_actors"}

    def _execute_actor_mapped_node(
        self,
        node: ComputeNode,
        chunk_kwargs_batch: List[List[Dict[str, Any]]],
    ) -> List[List[Any]]:
        ray = self._ensure_ray_runtime(node)
        actors = self._get_or_create_ray_actors(node, len(chunk_kwargs_batch))
        refs = [
            actor.run_batch.remote(chunk_kwargs)
            for actor, chunk_kwargs in zip(actors, chunk_kwargs_batch)
        ]
        return ray.get(refs)

    def _get_or_create_ray_actors(self, node: ComputeNode, actor_count: int) -> List[Any]:
        current_actors = self._ray_actor_cache.get(node.name, [])
        if len(current_actors) > actor_count:
            self._kill_ray_actors(current_actors[actor_count:])
            current_actors = current_actors[:actor_count]

        if len(current_actors) < actor_count:
            actor_class = self._build_ray_actor_class(node)
            serialized_callable = self._serialize_callable(node.func)
            current_actors.extend(
                actor_class.remote(serialized_callable)
                for _ in range(actor_count - len(current_actors))
            )

        self._ray_actor_cache[node.name] = current_actors
        return current_actors

    def _kill_ray_actors(self, actors: Iterable[Any]) -> None:
        try:
            import ray
        except ImportError:
            return

        for actor in actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                continue

    @staticmethod
    def _chunk_indexed_items(
        indexed_items: List[Tuple[Any, Any]],
        chunk_count: int,
    ) -> List[List[Tuple[Any, Any]]]:
        if not indexed_items:
            return []
        chunk_count = max(1, min(chunk_count, len(indexed_items)))
        base_size, remainder = divmod(len(indexed_items), chunk_count)
        chunks: List[List[Tuple[Any, Any]]] = []
        start = 0
        for idx in range(chunk_count):
            size = base_size + (1 if idx < remainder else 0)
            end = start + size
            chunks.append(indexed_items[start:end])
            start = end
        return [chunk for chunk in chunks if chunk]

    def _should_run(self, node: ComputeNode, data: Dict[str, Any]) -> bool:
        if node.condition is None:
            return True
        if callable(node.condition):
            return bool(node.condition(data))
        return bool(data.get(str(node.condition)))

    def _skipped_result(self, node: ComputeNode) -> Dict[str, Any]:
        skipped: Dict[str, Any] = {}
        for output in node.outputs:
            if node.map_input:
                skipped[output] = {} if node.merge_mode == "dict" else []
        return skipped

    def visualize(self, save_path: Optional[str] = None) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        pos = nx.spring_layout(self.graph)
        plt.figure(figsize=(12, 8))
        color_by_type = {
            NodeType.INPUT: "lightgreen",
            NodeType.COMPUTE: "lightblue",
            NodeType.OUTPUT: "lightcoral",
        }
        node_colors = [color_by_type[self.nodes[node_name].node_type] for node_name in self.graph.nodes]
        nx.draw(
            self.graph,
            pos,
            with_labels=True,
            node_color=node_colors,
            node_size=1800,
            font_size=9,
            font_weight="bold",
            arrowsize=20,
        )
        plt.title("Compute Graph")
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        else:
            plt.show()

    def close(self) -> None:
        for executor in self._executor_cache.values():
            executor.shutdown(wait=False, cancel_futures=False)
        self._executor_cache.clear()
        for actors in self._ray_actor_cache.values():
            self._kill_ray_actors(actors)
        self._ray_actor_cache.clear()


def none_step(observation: Any):
    return observation, 0.0, True, False, {}


def _execute_serialized_callable(serialized_callable: bytes, kwargs: Dict[str, Any]) -> Any:
    try:
        import cloudpickle
    except ImportError as exc:
        raise RuntimeError("Ray remote compute-graph execution requires `cloudpickle`") from exc

    func = cloudpickle.loads(serialized_callable)
    return func(**kwargs)


def _execute_serialized_callable_batch(serialized_callable: bytes, kwargs_batch: List[Dict[str, Any]]) -> List[Any]:
    try:
        import cloudpickle
    except ImportError as exc:
        raise RuntimeError("Ray remote compute-graph execution requires `cloudpickle`") from exc

    func = cloudpickle.loads(serialized_callable)
    return [func(**kwargs) for kwargs in kwargs_batch]


class _SerializedCallableActor:
    def __init__(self, serialized_callable: bytes):
        try:
            import cloudpickle
        except ImportError as exc:
            raise RuntimeError("Ray remote compute-graph execution requires `cloudpickle`") from exc

        self._func = cloudpickle.loads(serialized_callable)

    def run(self, kwargs: Dict[str, Any]) -> Any:
        return self._func(**kwargs)

    def run_batch(self, kwargs_batch: List[Dict[str, Any]]) -> List[Any]:
        return [self._func(**kwargs) for kwargs in kwargs_batch]


def _normalize_done_flag(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value) and all(bool(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return bool(value) and all(_normalize_done_flag(v) for v in value)
    if isinstance(value, np.ndarray):
        return bool(value.size) and bool(np.all(value))
    return bool(value)


class ProxyEnv(gym.Env):
    """Compatibility wrapper that can execute compute-graph annotated envs."""

    metadata = {"render_modes": []}

    def __init__(self, **kwargs):
        super().__init__()
        env_module = kwargs.pop("module")
        env_class_name = kwargs.pop("class")

        env_kwargs = copy.deepcopy(kwargs)
        env_kwargs["module"] = env_module
        env_kwargs["name"] = env_class_name
        self.base_env = AnyModule(env_kwargs)()

        self.multi_agent_env = bool(kwargs.get("multi_agent_env", False))
        self.training_agent_key = kwargs.get("training_agent_key")
        requested_proxy_mode = kwargs.pop("_proxy_mode", kwargs.get("compute_graph_proxy_mode", "auto"))
        if requested_proxy_mode == "auto":
            if self.multi_agent_env and self.training_agent_key:
                requested_proxy_mode = "single_agent"
            elif self.multi_agent_env:
                requested_proxy_mode = "multi_agent"
            else:
                requested_proxy_mode = "single_agent"
        self.proxy_mode = requested_proxy_mode
        self.current_obs = None

        agents_cfg = kwargs.get("agents", {})
        self.scripted_agents = (
            MultiAgent(env=self, agents=agents_cfg)
            if self.proxy_mode == "single_agent" and self.multi_agent_env and agents_cfg
            else None
        )

        if self.proxy_mode == "single_agent" and self.multi_agent_env:
            self.observation_space = getattr(self.base_env, "observation_space_dict", self.base_env.observation_space)[
                self.training_agent_key
            ]
            self.action_space = getattr(self.base_env, "action_space_dict", self.base_env.action_space)[
                self.training_agent_key
            ]
        else:
            self.observation_space = getattr(self.base_env, "observation_space", None)
            self.action_space = getattr(self.base_env, "action_space", None)
        self.auto_reset = True
        self.done = False
        self.env_state = None
        self.step_result = None
        self.compiled_graph_summary = None

        self.compute_graph: Optional[ComputeGraph] = None
        try:
            compute_graph = ComputeGraph(config=kwargs)
            compute_graph.build_from_env(self.base_env)
            self.compute_graph = compute_graph
            self.compiled_graph_summary = {
                "node_count": len(compute_graph.nodes),
                "nodes": list(compute_graph.nodes.keys()),
            }
        except Exception:
            self.compute_graph = None

    def reset(self, **kwargs):
        self.done = False
        self.env_state = None
        self.auto_reset = kwargs.get("auto_reset", True)
        kwargs.pop("auto_reset", None)
        result = self.base_env.reset(**kwargs)
        if isinstance(result, tuple) and len(result) == 2:
            obs, info = result
        else:
            obs, info = result, {}
        self.current_obs = obs
        if self.proxy_mode == "single_agent" and self.multi_agent_env:
            agent_info = info.get(self.training_agent_key, {}) if isinstance(info, dict) else info
            agent_obs = obs[self.training_agent_key]
            self.step_result = none_step(agent_obs)
            return agent_obs, agent_info
        self.step_result = none_step(obs)
        return obs, info

    def step(self, action, delta: float = 1.0):
        del delta
        if self.done and not self.auto_reset:
            return self.step_result

        env_action = self._normalize_action_input(action)
        if self.compute_graph is None:
            result = self.base_env.step(env_action)
        else:
            result_map = self.compute_graph.execute({"action": env_action, "env_state": self.env_state})
            observation = result_map.get("observation")
            reward = result_map.get("reward", 0.0)
            terminated = result_map.get("terminated", result_map.get("done", False))
            truncated = result_map.get("truncated", False)
            info = result_map.get("info", {})
            self.env_state = result_map.get("env_state")
            result = (observation, reward, terminated, truncated, info)

        if not isinstance(result, tuple):
            raise TypeError(f"Unsupported env step result type: {type(result)!r}")

        if len(result) == 4:
            observation, reward, terminated, info = result
            truncated = False
        elif len(result) == 5:
            observation, reward, terminated, truncated, info = result
        else:
            raise ValueError(f"Unsupported env step result length: {len(result)}")

        self.current_obs = observation
        if self.proxy_mode == "single_agent" and self.multi_agent_env:
            agent_obs = observation[self.training_agent_key]
            agent_reward = reward.get(self.training_agent_key, 0.0)
            agent_terminated = terminated.get(self.training_agent_key, False) if isinstance(terminated, dict) else bool(terminated)
            agent_truncated = truncated.get(self.training_agent_key, False) if isinstance(truncated, dict) else bool(truncated)
            agent_info = info.get(self.training_agent_key, {}) if isinstance(info, dict) else info
            current_result = (agent_obs, agent_reward, agent_terminated, agent_truncated, agent_info)
            self.step_result = current_result
            self.done = bool(agent_terminated or agent_truncated)
            if self.done and self.auto_reset:
                self.reset()
            return current_result

        current_result = (observation, reward, terminated, truncated, info)
        self.step_result = current_result
        self.done = _normalize_done_flag(terminated) or _normalize_done_flag(truncated)
        if self.done and self.auto_reset:
            self.reset()
        return current_result

    def render(self):
        if hasattr(self.base_env, "render"):
            return self.base_env.render()
        return None

    def close(self):
        if self.compute_graph is not None:
            self.compute_graph.close()
        if hasattr(self.base_env, "close"):
            return self.base_env.close()
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_env, name)

    def _normalize_action_input(self, action: Any) -> Any:
        if not (self.proxy_mode == "single_agent" and self.multi_agent_env):
            return action

        all_actions = {self.training_agent_key: action}
        current_obs = self.current_obs or {}
        action_space_dict = getattr(self.base_env, "action_space_dict", None)
        for agent_name, obs in current_obs.items():
            if agent_name == self.training_agent_key:
                continue
            if self.scripted_agents is not None and agent_name in self.scripted_agents.agents:
                predicted = self._agent_predict(self.scripted_agents.agents[agent_name], obs)
                if predicted is not None:
                    all_actions[agent_name] = predicted
                    continue
            if isinstance(action_space_dict, gym.spaces.Dict):
                all_actions[agent_name] = _zero_action_from_space(action_space_dict[agent_name])
        return all_actions

    def _agent_predict(self, agent: Any, obs: Any) -> Any:
        try:
            result = agent.predict(observations=obs, deterministic=True)
            return result[0] if isinstance(result, tuple) else result
        except TypeError:
            pass
        try:
            result = agent.predict(obs, deterministic=True)
            return result[0] if isinstance(result, tuple) else result
        except TypeError:
            pass
        result = agent.predict(obs)
        return result[0] if isinstance(result, tuple) else result


def compute_node(
    inputs: Optional[List[str]] = None,
    outputs: Optional[List[str]] = None,
    node_type: NodeType = NodeType.COMPUTE,
    parallel_degree: int = 1,
    reinput: bool = False,
    reinput_inputs: Optional[List[Any]] = None,
    reinput_input: Optional[str] = None,
    reinput_max_parallel: int = 1,
    map_input: Optional[str] = None,
    merge_mode: str = "list",
    condition: Optional[Any] = None,
    parallel_degree_attr: Optional[str] = None,
    ray_remote_args: Optional[Dict[str, Any]] = None,
    ray_remote_args_attr: Optional[str] = None,
):
    del reinput_inputs

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func._compute_node_info = {
            "inputs": list(inputs or []),
            "outputs": list(outputs or []),
            "type": node_type.value,
            "parallel_degree": parallel_degree,
            "reinput": reinput,
            "reinput_input": reinput_input,
            "reinput_max_parallel": reinput_max_parallel,
            "map_input": map_input or reinput_input,
            "merge_mode": merge_mode,
            "condition": condition,
            "parallel_degree_attr": parallel_degree_attr,
            "ray_remote_args": dict(ray_remote_args or {}),
            "ray_remote_args_attr": ray_remote_args_attr,
        }
        return func

    return decorator


def input_node(outputs: List[str], **kwargs):
    return compute_node(inputs=[], outputs=outputs, node_type=NodeType.INPUT, **kwargs)


def output_node(inputs: List[str], outputs: Optional[List[str]] = None, **kwargs):
    return compute_node(inputs=inputs, outputs=outputs or [], node_type=NodeType.OUTPUT, **kwargs)


def map_node(
    collection: str,
    outputs: List[str],
    parallel_degree: int = 1,
    merge_mode: str = "list",
    parallel_degree_attr: Optional[str] = None,
    ray_remote_args_attr: Optional[str] = None,
    **kwargs,
):
    return compute_node(
        inputs=[collection],
        outputs=outputs,
        map_input=collection,
        parallel_degree=parallel_degree,
        parallel_degree_attr=parallel_degree_attr,
        ray_remote_args_attr=ray_remote_args_attr,
        merge_mode=merge_mode,
        **kwargs,
    )


def reduce_node(inputs: List[str], outputs: List[str], **kwargs):
    return compute_node(inputs=inputs, outputs=outputs, **kwargs)


def has_compute_graph_annotations(target: Any) -> bool:
    cls = target if inspect.isclass(target) else type(target)
    for attr_name in dir(cls):
        attr = getattr(cls, attr_name, None)
        if callable(attr) and hasattr(attr, "_compute_node_info"):
            return True
    return False


def load_env_class(module_name: str, class_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def should_use_compute_graph_proxy(config: Dict[str, Any]) -> bool:
    explicit = config.get("use_compute_graph_proxy")
    if explicit is not None:
        return bool(explicit)
    env_class = load_env_class(config["module"], config["class"])
    return has_compute_graph_annotations(env_class)


def _zero_action_from_space(space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.Discrete):
        return 0
    if isinstance(space, gym.spaces.MultiDiscrete):
        return np.zeros(space.nvec.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.MultiBinary):
        return np.zeros(space.n, dtype=space.dtype)
    return space.sample()


def check_multiple_nodes_outputs(step_data: Dict[str, Any], nodes: Dict[str, ComputeNode]) -> Dict[str, bool]:
    results: Dict[str, bool] = {}
    for node_name, node in nodes.items():
        if not node.outputs:
            results[node_name] = True
            continue
        results[node_name] = all(output in step_data for output in node.outputs)
    return results


def find_executable_nodes(graph: ComputeGraph, step_data: Dict[str, Any]) -> List[str]:
    existing_outputs = set(step_data.keys())
    executable_nodes: List[str] = []

    for node_name, node in graph.nodes.items():
        if node.outputs and all(output in existing_outputs for output in node.outputs):
            continue
        if not set(node.inputs).issubset(existing_outputs):
            continue
        executable_nodes.append(node_name)

    return executable_nodes
