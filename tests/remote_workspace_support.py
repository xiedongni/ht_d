from __future__ import annotations

from pathlib import Path


def build_remote_workspace_root(tmp_path: Path) -> Path:
    workspace_root = tmp_path / "remote_workspace"
    package_dir = workspace_root / "remote_pkg"
    vendor_dir = workspace_root / "vendor_lib"
    tools_dir = workspace_root / "tools"
    native_dir = workspace_root / "native"

    package_dir.mkdir(parents=True, exist_ok=True)
    vendor_dir.mkdir(parents=True, exist_ok=True)
    tools_dir.mkdir(parents=True, exist_ok=True)
    native_dir.mkdir(parents=True, exist_ok=True)

    (package_dir / "__init__.py").write_text("REMOTE_WORKSPACE = True\n", encoding="utf-8")
    (vendor_dir / "__init__.py").write_text(
        "from .helpers import build_state, initial_state, reward_for_action\n",
        encoding="utf-8",
    )
    (vendor_dir / "helpers.py").write_text(
        """
from __future__ import annotations

import numpy as np


def initial_state() -> np.ndarray:
    return np.array([7.0, 7.0], dtype=np.float32)


def build_state(step: int, action: int) -> np.ndarray:
    return np.array([7.0 + step, float(action)], dtype=np.float32)


def reward_for_action(action: int) -> float:
    return float(action) + 0.25
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (package_dir / "remote_env.py").write_text(
        """
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from vendor_lib import build_state, initial_state, reward_for_action


_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
_TOOL_PATH = _WORKSPACE_ROOT / "tools" / "echo_tool.exe"
_DLL_PATH = _WORKSPACE_ROOT / "native" / "demo.dll"


def _run_tool(argument: str) -> str:
    completed = subprocess.run(
        ["bash", _TOOL_PATH.as_posix(), argument],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


class RemoteTinyCounterEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, **kwargs):
        super().__init__()
        self.max_steps = int(kwargs.get("max_episode_steps", 4))
        self.observation_space = gym.spaces.Box(low=0.0, high=100.0, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.steps = 0
        self.state = initial_state()
        self.dll_signature = _DLL_PATH.read_text(encoding="utf-8").strip()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        del options
        self.steps = 0
        self.state = initial_state()
        return self.state.copy(), {
            "source": "remote_workspace",
            "toolOutput": _run_tool("reset"),
            "dllSignature": self.dll_signature,
        }

    def step(self, action: int):
        self.steps += 1
        self.state = build_state(self.steps, int(action))
        reward = reward_for_action(int(action))
        terminated = self.steps >= self.max_steps
        truncated = False
        info = {
            "source": "remote_workspace",
            "steps": self.steps,
            "toolOutput": _run_tool(str(action)),
            "dllSignature": self.dll_signature,
        }
        return self.state.copy(), reward, terminated, truncated, info
""".strip()
        + "\n",
        encoding="utf-8",
    )

    tool_path = tools_dir / "echo_tool.exe"
    tool_path.write_text("#!/usr/bin/env bash\nprintf 'tool:%s' \"$1\"\n", encoding="utf-8")
    tool_path.chmod(0o755)
    (native_dir / "demo.dll").write_text("demo-dll-signature", encoding="utf-8")
    return workspace_root
