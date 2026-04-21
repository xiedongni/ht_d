from __future__ import annotations


def constant_action_policy(observation, value: float = 1.0):
    return float(value)


class ScaleObservationPolicy:
    def __init__(self, scale: float = 1.0, offset: float = 0.0):
        self.scale = float(scale)
        self.offset = float(offset)

    def __call__(self, observation):
        if isinstance(observation, (list, tuple)):
            total = sum(float(item) for item in observation)
        else:
            total = float(observation)
        return total * self.scale + self.offset
