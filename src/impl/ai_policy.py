from src.define.rl_alg import RLAlgorithm
from src.engine.auto_config import AnyModule


class AIPolicy(RLAlgorithm):
    def __init__(self, **kwargs):
        self.config = kwargs
        self.config["module"] = self.config.get("ai_module", "src.impl.stable_baseline_rl")
        self.config["name"] = self.config.get("ai_name", "SBRL")
        self.agent_name = self.config.get("agent_name", "red_0")
        self.policy = AnyModule(self.config)()


    def train(self, config: dict):
        self.policy.train(config)

    def save(self, config: dict):
        pass

    def load(self, config: dict):
        pass

    def predict(self, **kwargs):
        observations = kwargs.pop("observations")
        # print(observations, self.agent_name)
        if isinstance(observations, dict):
            observations = observations[self.agent_name]
        return self.policy.predict(observations = observations, **kwargs)