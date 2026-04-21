
from ast import Dict
import importlib
from typing import Any, Optional
from src.define.rl_alg import RLAlgorithm
from src.engine.auto_config import AnyModule, Lib
import gymnasium as gym

yaml_util = Lib("src.util.yaml_util")

load_config_to_dict = yaml_util.get_attr("load_config_to_dict")

class MultiAgentRL(RLAlgorithm):
    """多智能体强化学习管理器 - 通用实现"""
    
    def __init__(self, **kwargs):
        self.agents: Dict[str, Any] = {}
        self.training_agent_key = kwargs.get("training_agent_key")
        self.env = self._create_training_env(kwargs.get("env"))
        # 初始化所有智能体
        agents_config = kwargs.get("agents", {})
        self.agents_config = {}
        
        for agent_name, agent_config in agents_config.items():
            if "config_path" in agent_config:
                agent_config = load_config_to_dict(**agent_config)
            agent_config["env"] = self.env
            agent_config["agent_name"] = agent_name
            self.agents_config[agent_name] = agent_config
            self.agents[agent_name] = AnyModule(agent_config)()

    def done(self, **kwargs):
        """检查是否所有智能体都done"""
        done = kwargs.get("done")
        if training_agent_key := kwargs.get("training_agent_key", self.training_agent_key):
            return done.get(training_agent_key, False) if isinstance(done, dict) else done
        return all(done.values()) if isinstance(done, dict) else done
    
    def train(self, config: dict):
        """训练指定智能体，其他智能体只预测不训练"""
        env = config.get("env", self.env)
        training_agent_key = config.get("training_agent_key", self.training_agent_key)

        if not env:
            raise ValueError("需要提供环境")
        
        if not training_agent_key:
            raise ValueError("需要指定训练哪个智能体")
        
        # 获取要训练的智能体
        training_agent = self.agents.get(training_agent_key)
        if not training_agent:
            raise ValueError(f"智能体 {training_agent_key} 不存在")
        
        # 训练环境包装器
        
        
        # 调用智能体的train方法
        config_copy = config.copy()
        config_copy.update(self.agents_config.get(training_agent_key, {}))
        training_agent.train(config_copy)
    
    def _create_training_env(self, env):
        """创建训练环境包装器"""
        class TrainingEnv(gym.Env):
            def __init__(self, env, multi_agent_rl):
                self.env = env
                self.multi_agent_rl = multi_agent_rl
                self.training_agent_key = multi_agent_rl.training_agent_key
                self.current_obs = None

            @property
            def observation_space(self):
                return self.env.observation_space.get(self.training_agent_key)
            
            @property
            def action_space(self):
                return self.env.action_space.get(self.training_agent_key)
            
            def reset(self, **kwargs):
                info = {}
                self.current_obs = self.env.reset(**kwargs)
                if isinstance(self.current_obs, tuple):
                    self.current_obs, info = self.current_obs
                return self.current_obs.get(self.training_agent_key), info
            
            def step(self, trainer_action):
                # 构建所有智能体的动作
                all_actions = {}
                
                for agent_name, obs_dict in self.current_obs.items():
                    if agent_name == self.training_agent_key:
                        all_actions[agent_name] = trainer_action
                    else:
                        # 其他智能体使用预测动作
                        agent = self.multi_agent_rl.agents.get(agent_name)
                        if agent:
                            forbid = obs_dict.get("forbid", False) if isinstance(obs_dict, dict) else False
                            if not forbid:
                                obs = obs_dict
                                if isinstance(obs_dict, dict):
                                    obs = obs_dict.get("observation", obs_dict.get("observations"))
                                if obs is not None:
                                    action = self._agent_predict(agent, obs, training=False)
                                    all_actions[agent_name] = action
                
                # 环境执行
                next_obs, rewards, terminated, truncated, infos = self.env.step(all_actions)
                self.current_obs = next_obs
                
                # 返回训练智能体的结果
                trainer_reward = rewards.get(self.training_agent_key, 0)
                trainer_done = terminated.get(self.training_agent_key, False) if isinstance(terminated, dict) else terminated
                
                return next_obs.get(self.training_agent_key), trainer_reward, trainer_done, truncated.get(self.training_agent_key, False) if isinstance(truncated, dict) else truncated, infos.get(self.training_agent_key, {}) if isinstance(infos, dict) else infos
            
            
            def _agent_predict(self, agent, obs, training=False):
                """智能体预测"""
                try:
                    # 尝试不同预测方式
                    if hasattr(agent, "predict"):
                        result = agent.predict(obs, deterministic=not training)
                        return result[0] if isinstance(result, tuple) else result
                    else:
                        return agent.predict(obs)
                except:
                    return None
            
            def __getattr__(self, name):
                """转发其他方法"""
                return getattr(self.env, name)
        
        return TrainingEnv(env, self)
    
    def save(self, config: dict):
        """保存所有智能体"""
        for agent_name, agent in self.agents.items():
            agent.save(config)
    
    def load(self, config: dict):
        """加载所有智能体"""
        for agent_name, agent in self.agents.items():
            agent.load(config)
    
    def predict(self, **kwargs):
        """所有智能体预测"""
        observations = kwargs.get("observations")

        if not observations:
            raise ValueError("需要观测值")
        
        actions = {}
        
        for agent_name, obs_dict in observations.items():
            agent = self.agents.get(agent_name)
            if not agent:
                actions[agent_name] = None
                continue

            forbid = obs_dict.get("forbid", False) if isinstance(obs_dict, dict) else False
            if forbid:
                actions[agent_name] = None
                continue

            obs = obs_dict
            if isinstance(obs_dict, dict):
                obs = obs_dict.get("observations", obs_dict.get("observation"))
            copy_config = kwargs.copy()
            copy_config["observations"] = obs
            if obs is not None:
                action = self._single_predict(agent, **copy_config)
                actions[agent_name] = action
        return actions
    
    def _single_predict(self, agent, **kwargs):
        """单个智能体预测"""
        try:
            if hasattr(agent, "predict"):
                result = agent.predict(**kwargs)
                return result[0] if isinstance(result, tuple) else result
            else:
                raise ValueError("Agent has no predict method")
        except Exception as e:
            raise e
    
    def get_agent(self, agent_name: str) -> Optional[Any]:
        """获取智能体"""
        return self.agents.get(agent_name)
    
    def get_agent_names(self):
        """获取所有智能体名称"""
        return list(self.agents.keys())
    
    def add_agent(self, agent_name: str, agent_config: dict):
        """添加智能体"""
        self.agents[agent_name] = AnyModule(agent_config)()
    
    def remove_agent(self, agent_name: str):
        """移除智能体"""
        if agent_name in self.agents:
            del self.agents[agent_name]



