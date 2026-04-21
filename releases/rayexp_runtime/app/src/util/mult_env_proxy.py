import gymnasium as gym
from src.config_runtime import instantiate_component, resolve_config_references
from src.engine.auto_config import Lib
from src.http_file_storage import is_http_url, materialize_http_artifact
from src.object_storage import is_object_storage_uri, materialize_object_storage_artifact

yaml_util = Lib("src.util.yaml_util")

load_config_to_dict = yaml_util.get_attr("load_config_to_dict")


def _resolve_agent_model_path(agent_config):
    model_path = (
        agent_config.get("model_path")
        or agent_config.get("load_path")
        or agent_config.get("checkpoint_path")
        or agent_config.get("path")
    )
    model_path_text = str(model_path or "").strip()
    if not model_path_text:
        return None
    if is_http_url(model_path_text):
        cache_dir = agent_config.get("download_cache_dir")
        return materialize_http_artifact(model_path_text, cache_dir=cache_dir)
    if is_object_storage_uri(model_path_text):
        cache_dir = agent_config.get("download_cache_dir")
        storage_cfg = agent_config.get("storage", {}) if isinstance(agent_config.get("storage"), dict) else {}
        return materialize_object_storage_artifact(model_path_text, storage_cfg=storage_cfg, cache_dir=cache_dir)
    return model_path_text


def _load_agent_if_needed(agent, agent_config):
    if not bool(agent_config.get("inference_only", False)):
        return agent
    model_path = _resolve_agent_model_path(agent_config)
    if not model_path:
        return agent
    if hasattr(agent, "load"):
        agent.load({"path": model_path})
    return agent

class MultiAgent:

    def __init__(self, **kwargs):
        self.agents = {}
        self.agents_config = {}
        self.env = kwargs.get("env")
        for agent_name, agent_config in kwargs.get("agents", {}).items():
            agent_config = resolve_config_references(agent_config)
            agent_config["env"] = self.env
            agent_config["agent_name"] = agent_name
            if bool(agent_config.get("inference_only", False)):
                agent_config.setdefault("policy_agent_key", agent_name)
            self.agents_config[agent_name] = agent_config
            self.agents[agent_name] = _load_agent_if_needed(instantiate_component(agent_config), agent_config)

class MulTrainingEnv(gym.Env):
    def __init__(self, **kwargs):
        self.env = kwargs.pop("env")
        self.training_agent_key = kwargs.get("training_agent_key")
        self.multi_agent = MultiAgent(env=self, **kwargs)
        self.current_obs = None
        
    @property
    def observation_space(self):
        return self.env.observation_space.get(self.training_agent_key)
    
    @property
    def action_space(self):
        return self.env.action_space.get(self.training_agent_key)
    
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        info = {}
        if isinstance(obs, tuple):
            obs, info = obs
        self.current_obs = obs
        return obs.get(self.training_agent_key), info.get(self.training_agent_key, {}) if isinstance(info, dict) else info
    
    def construct_actions(self, trainer_action):
        all_actions = {}
        for agent_name, obs_dict in self.current_obs.items():
            if agent_name == self.training_agent_key:
                all_actions[agent_name] = trainer_action
            else:
                # 其他智能体使用预测动作
                agent = self.multi_agent.agents.get(agent_name)
                if agent:
                    forbid = obs_dict.get("forbid", False) if isinstance(obs_dict, dict) else False
                    if not forbid:
                        obs = obs_dict
                        if isinstance(obs_dict, dict):
                            obs = obs_dict.get("observation", obs_dict.get("observations"))
                        if obs is not None:
                            action = self._agent_predict(agent, obs, training=False)
                            all_actions[agent_name] = action
        return all_actions

    def process_results(self, all_results):
        """处理所有智能体的结果，返回训练智能体的结果"""
        trainer_result = {}
        if isinstance(all_results, tuple) and len(all_results) == 5:
            observation, rewards, terminated, truncated, infos = all_results
            self.current_obs = observation
            trainer_result['observation'] = observation.get(self.training_agent_key)
            trainer_result['reward'] = rewards.get(self.training_agent_key, 0)
            trainer_result['terminated'] = terminated.get(self.training_agent_key, False) if isinstance(terminated, dict) else terminated
            trainer_result['truncated'] = truncated.get(self.training_agent_key, False) if isinstance(truncated, dict) else truncated
            trainer_result['info'] = infos.get(self.training_agent_key, {}) if isinstance(infos, dict) else infos
        return trainer_result
    
    
    def step(self, trainer_action):
        # print("Trainer Step - Action Received:", trainer_action)
        # 构建所有智能体的动作
        all_actions = self.construct_actions(trainer_action)
        
        # 环境执行
        observation, rewards, terminated, truncated, infos = self.env.step(all_actions)
        self.current_obs = observation
        
        return self.process_results((observation, rewards, terminated, truncated, infos))
    
    
    def _agent_predict(self, agent, obs, training=False):
        """智能体预测"""
        try:
            if not hasattr(agent, "predict"):
                return None

            # First try keyword style used by RLAlgorithm wrappers in this codebase.
            try:
                result = agent.predict(observations=obs, deterministic=not training)
                return result[0] if isinstance(result, tuple) else result
            except TypeError:
                pass

            # Fallbacks for legacy/third-party policy signatures.
            try:
                result = agent.predict(obs, deterministic=not training)
                return result[0] if isinstance(result, tuple) else result
            except TypeError:
                pass

            result = agent.predict(obs)
            return result[0] if isinstance(result, tuple) else result
        except Exception:
            return None
    
    def __getattr__(self, name):
        """转发其他方法"""
        if name == "env":
            raise AttributeError("'TrainingEnv' object has no attribute 'env'")
        env = object.__getattribute__(self, "env")
        return getattr(env, name)

    def __dir__(self):
        """让 dir() 包含被代理环境的方法/属性"""
        base_attrs = set(super().__dir__())
        try:
            env = object.__getattribute__(self, "env")
            env_attrs = set(dir(env))
        except AttributeError:
            env_attrs = set()
        return sorted(base_attrs | env_attrs)
