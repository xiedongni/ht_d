
from src.define.rl_alg import RLAlgorithm
from src.engine.auto_config import AnyModule


class SBRL(RLAlgorithm):
    def __init__(self, **kwargs):
        self.config = kwargs
        self.config["module"] = "stable_baselines3"
        self.config["name"] = self.config.get("algorithm", "PPO")
        self.config["tensorboard_log"] = None
        # print("Stable Baselines RL Algorithm 初始化配置:", self.config)
        self.sb_alg = AnyModule(self.config)()


    def train(self, config: dict):
        # 实现Stable Baselines的训练逻辑
        total_timesteps = config.get("total_timesteps", 100000)
        self.sb_alg.learn(
            total_timesteps=total_timesteps,
        )

    def save(self, config: dict):
        # 实现Stable Baselines的保存逻辑
        path = config.get("path", "model.zip")
        self.sb_alg.save(path)

    def load(self, config: dict):
        # 实现Stable Baselines的加载逻辑
        path = config.get("path", "model.zip")
        # stable-baselines3 的 load 返回新模型实例，需要重新赋值
        self.sb_alg = self.sb_alg.load(path)
        return self

    def predict(self, **kwargs):
        # 实现Stable Baselines的预测逻辑
        observations = kwargs.get("observations")
        deterministic = kwargs.get("deterministic", True)
        actions, _ = self.sb_alg.predict(observations, deterministic=deterministic)
        return actions