from abc import ABC, abstractmethod


class RLAlgorithm(ABC):

    def done(self, **kwargs):
        """检查是否done"""
        done = kwargs.get("done")
        return all(done.values()) if isinstance(done, dict) else done
   
    @abstractmethod
    def train(self, config:dict):
        """
        Docstring for train
        
        :param self: Description
        :param config: Description
        :type config: dict
        """
        pass

    @abstractmethod
    def save(self, config:dict):
        """
        Docstring for save
        
        :param self: Description
        :param config: Description
        :type config: dict

        path = config.get("path", "model.zip")
        """
        pass

    @abstractmethod
    def load(self, config:dict):
        """
        Docstring for load
        
        :param self: Description
        :param config: Description
        :type config: dict

        path = config.get("path", "model.zip")
        """
        pass

    @abstractmethod
    def predict(self, **kwargs):
        """
        observations = kwargs.get("observations") or kwargs.get("obs")
        deterministic = kwargs.get("deterministic", True)
        Returns:
            actions 
        """
        pass