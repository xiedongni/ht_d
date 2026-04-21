from __future__ import annotations

from src.envs.wrappers import ObservationNoiseWrapper


class ProjectObservationNoiseWrapper(ObservationNoiseWrapper):
    """Project-local alias used to prove that environment wrappers can live inside the project workspace."""

    pass
