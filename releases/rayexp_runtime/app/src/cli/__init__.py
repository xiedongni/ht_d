from __future__ import annotations

import importlib

__all__ = ["main"]

_LAZY_EXPORTS = {
    "main": ("src.cli.app", "main"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'src.cli' has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)
