from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def load_env_defaults(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError(f"expected dict settings in {path}, got {type(data)!r}")
    return data


def compute_reward_scale(base_scale: float, reward_bonus: float) -> float:
    return float(np.clip(base_scale + reward_bonus, 0.1, 10.0))


def tool_signature(tool_path: Path) -> str:
    output = subprocess.check_output(["bash", tool_path.as_posix()], text=True).strip()
    return output


def _native_library_filename() -> str:
    if sys.platform.startswith("linux"):
        return "libdemo_native.so"
    if sys.platform == "darwin":
        return "libdemo_native.dylib"
    if sys.platform in {"win32", "cygwin"}:
        return "demo_native.dll"
    raise RuntimeError(f"unsupported platform for demo native library: {sys.platform}")


def build_demo_native_library(project_root: Path) -> Path:
    project_root = Path(project_root).resolve()
    output_dir = project_root / "outputs" / "native"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / _native_library_filename()
    if output_path.exists():
        return output_path

    build_script = project_root / "resources" / "bin" / "build_demo_native.sh"
    source_path = project_root / "resources" / "lib" / "demo_native.c"
    if not build_script.is_file():
        raise FileNotFoundError(f"demo native build script not found: {build_script}")
    if not source_path.is_file():
        raise FileNotFoundError(f"demo native source not found: {source_path}")

    completed = subprocess.run(
        ["bash", build_script.as_posix(), source_path.as_posix(), output_path.as_posix()],
        check=True,
        capture_output=True,
        text=True,
    )
    if not output_path.exists():
        raise RuntimeError(
            "demo native build script finished without producing the expected library. "
            f"stdout={completed.stdout!r} stderr={completed.stderr!r}"
        )
    return output_path


def _load_demo_native_library(project_root: Path):
    library_path = build_demo_native_library(project_root)
    library = ctypes.CDLL(library_path.as_posix())
    library.demo_hello_message.restype = ctypes.c_char_p
    library.demo_add.argtypes = [ctypes.c_int, ctypes.c_int]
    library.demo_add.restype = ctypes.c_int
    return library_path, library


def native_add_numbers(project_root: Path, left: int, right: int) -> Dict[str, Any]:
    library_path, library = _load_demo_native_library(project_root)
    left_int = int(left)
    right_int = int(right)
    return {
        "path": library_path.as_posix(),
        "inputs": [left_int, right_int],
        "result": int(library.demo_add(left_int, right_int)),
    }


def native_library_summary(project_root: Path) -> Dict[str, Any]:
    library_path, library = _load_demo_native_library(project_root)
    message = library.demo_hello_message()
    if not isinstance(message, (bytes, bytearray)):
        raise TypeError(f"expected bytes from demo_hello_message, got {type(message)!r}")
    add_demo = native_add_numbers(project_root, 2, 3)
    return {
        "path": library_path.as_posix(),
        "message": bytes(message).decode("utf-8"),
        "sum_2_3": int(add_demo["result"]),
    }
