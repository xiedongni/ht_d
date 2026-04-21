"""Hydra + Ray RL Framework package.

Keep package import light-weight so submodules can be imported in remote
execution contexts before optional runtime dependencies are installed.
"""

from __future__ import annotations

import importlib

__all__ = [
    "ComputeGraph",
    "compute_node",
    "input_node",
    "output_node",
    "TrainingCoordinator",
    "CustomEnv",
    "CustomEnvNoNumpy",
    "main"
]

__version__ = "1.0.0"
__author__ = "Hydra + Ray RL Framework"


_LAZY_EXPORTS = {
    "ComputeGraph": ("src.compute_graph", "ComputeGraph"),
    "compute_node": ("src.compute_graph", "compute_node"),
    "input_node": ("src.compute_graph", "input_node"),
    "output_node": ("src.compute_graph", "output_node"),
    "TrainingCoordinator": ("src.training_coordinator", "TrainingCoordinator"),
    "CustomEnv": ("src.custom_env", "CustomEnv"),
    "CustomEnvNoNumpy": ("src.custom_env_no_numpy", "CustomEnvNoNumpy"),
    "main": ("src.cli.app", "main"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)
