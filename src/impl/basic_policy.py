import copy
import inspect

from src.define.rl_alg import RLAlgorithm
from src.engine.auto_config import AnyModule


class BasicPolicy(RLAlgorithm):
    _WRAPPER_KEYS = {
        "module",
        "name",
        "class",
        "policy_module",
        "policy",
        "policy_class",
        "agent_name",
        "inference_only",
        "parameters",
        "params",
    }

    def __init__(self, **kwargs):
        self.config = {key: self._safe_clone(value) for key, value in kwargs.items()}
        self.agent_name = self.config.get("agent_name", "blue_0")
        policy_config = self._build_policy_config()
        policy_loader = AnyModule(policy_config)
        self.policy = policy_loader() if inspect.isclass(policy_loader.target) else policy_loader

    @staticmethod
    def _safe_clone(value):
        try:
            return copy.deepcopy(value)
        except Exception:
            return value

    def _build_policy_config(self) -> dict:
        policy_name = str(self.config.get("policy_class") or self.config.get("policy") or "random_B_impulse").strip()
        policy_config = {
            "module": self.config.get("policy_module", "src.envs.ob_gym_multi"),
            "name": policy_name,
        }
        for key, value in self.config.items():
            if key in self._WRAPPER_KEYS:
                continue
            policy_config[key] = self._safe_clone(value)
        for field_name in ("parameters", "params"):
            value = self.config.get(field_name)
            if isinstance(value, dict):
                policy_config.update(self._safe_clone(value))
        policy_config.setdefault("agent_name", self.agent_name)
        return policy_config

    def _invoke_callable(self, target, observations=None, **kwargs):
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return target(observations)

        parameters = signature.parameters
        has_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
        filtered_kwargs = dict(kwargs)
        if not has_kwargs:
            filtered_kwargs = {key: value for key, value in filtered_kwargs.items() if key in parameters}

        positional_params = [
            name
            for name, param in parameters.items()
            if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if positional_params:
            filtered_kwargs.pop(positional_params[0], None)
            return target(observations, **filtered_kwargs)
        if "observations" in parameters or has_kwargs:
            filtered_kwargs["observations"] = observations
            return target(**filtered_kwargs)
        if "observation" in parameters:
            filtered_kwargs["observation"] = observations
            return target(**filtered_kwargs)
        return target(**filtered_kwargs)

    def train(self, config: dict):
        pass

    def save(self, config: dict):
        pass

    def load(self, config: dict):
        pass

    def predict(self, observations=None, **kwargs):
        observations = kwargs.get("observations", observations)
        if isinstance(observations, dict):
            observations = observations[self.agent_name]
        runtime_kwargs = {key: value for key, value in kwargs.items() if key != "observations"}
        if hasattr(self.policy, "predict"):
            return self._invoke_callable(self.policy.predict, observations=observations, **runtime_kwargs)
        if isinstance(self.policy, AnyModule):
            return self.policy(observations, **runtime_kwargs)
        if callable(self.policy):
            return self._invoke_callable(self.policy, observations=observations, **runtime_kwargs)
        raise TypeError(f"Configured policy for agent '{self.agent_name}' is not callable")
