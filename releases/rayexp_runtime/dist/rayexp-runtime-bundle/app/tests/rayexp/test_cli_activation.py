from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _require_shell(shell_name: str) -> None:
    if shutil.which(shell_name) is None:
        pytest.skip(f"{shell_name} is not installed in the test environment")


def test_activation_script_exposes_rayexp_command(rayexp_project: Path, tmp_path: Path):
    _require_shell("bash")
    repo_root = _repo_root()
    activate_script = repo_root / "scripts" / "rayexp-activate.sh"
    command = (
        f"source {activate_script.as_posix()} {rayexp_project.as_posix()} >/dev/null && "
        "rayexp status"
    )
    completed = subprocess.run(
        ["bash", "-lc", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["project"]["name"] == "rayexp-demo"
    assert payload["project"]["root_dir"] == rayexp_project.resolve().as_posix()


def test_wrapper_uses_project_dir_from_environment(rayexp_project: Path, tmp_path: Path):
    repo_root = _repo_root()
    wrapper = repo_root / "scripts" / "rayexp"
    env = os.environ.copy()
    env["RAYEXP_PROJECT_DIR"] = rayexp_project.as_posix()
    completed = subprocess.run(
        [wrapper.as_posix(), "status"],
        cwd=tmp_path.as_posix(),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["project"]["name"] == "rayexp-demo"
    assert payload["project"]["root_dir"] == rayexp_project.resolve().as_posix()


def test_activation_script_registers_bash_completion(rayexp_project: Path, tmp_path: Path):
    _require_shell("bash")
    repo_root = _repo_root()
    activate_script = repo_root / "scripts" / "rayexp-activate.sh"
    command = (
        f"source {activate_script.as_posix()} {rayexp_project.as_posix()} >/dev/null && "
        "complete -p rayexp"
    )
    completed = subprocess.run(
        ["bash", "-lc", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "complete -o nosort -F _rayexp_completion rayexp" in completed.stdout


def test_bash_completion_suggests_project_experiments(rayexp_project: Path, tmp_path: Path):
    _require_shell("bash")
    repo_root = _repo_root()
    activate_script = repo_root / "scripts" / "rayexp-activate.sh"
    command = (
        f"source {activate_script.as_posix()} {rayexp_project.as_posix()} >/dev/null && "
        "COMP_WORDS=(rayexp run exp) && "
        "COMP_CWORD=2 && "
        "COMPREPLY=() && "
        "_rayexp_completion && "
        "printf '%s\n' \"${COMPREPLY[@]}\""
    )
    completed = subprocess.run(
        ["bash", "-lc", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "experiments/" in completed.stdout.splitlines()


def test_bash_completion_suggests_plan_commands_and_plan_files(rayexp_project: Path, tmp_path: Path):
    _require_shell("bash")
    repo_root = _repo_root()
    activate_script = repo_root / "scripts" / "rayexp-activate.sh"
    (rayexp_project / "plans").mkdir(parents=True, exist_ok=True)
    (rayexp_project / "plans" / "demo.yaml").write_text("name: demo\nplan:\n  steps: []\n", encoding="utf-8")
    command = (
        f"source {activate_script.as_posix()} {rayexp_project.as_posix()} >/dev/null && "
        "COMP_WORDS=(rayexp pl) && "
        "COMP_CWORD=1 && "
        "COMPREPLY=() && "
        "_rayexp_completion && "
        "printf 'TOP=%s\n' \"${COMPREPLY[@]}\" && "
        "COMP_WORDS=(rayexp plan r) && "
        "COMP_CWORD=2 && "
        "COMPREPLY=() && "
        "_rayexp_completion && "
        "printf 'SUB=%s\n' \"${COMPREPLY[@]}\" && "
        "COMP_WORDS=(rayexp plan run pl) && "
        "COMP_CWORD=3 && "
        "COMPREPLY=() && "
        "_rayexp_completion && "
        "printf 'FILE=%s\n' \"${COMPREPLY[@]}\""
    )
    completed = subprocess.run(
        ["bash", "-lc", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    lines = completed.stdout.splitlines()
    assert "TOP=plan" in lines
    assert "SUB=run" in lines
    assert "FILE=plans/" in lines or "FILE=plans/demo.yaml" in lines


def test_shell_init_script_registers_zsh_completion(rayexp_project: Path, tmp_path: Path):
    _require_shell("zsh")
    repo_root = _repo_root()
    shell_init_script = repo_root / "scripts" / "rayexp-shell-init.sh"
    command = (
        f"source {shell_init_script.as_posix()} && "
        f"export RAYEXP_PROJECT_DIR={rayexp_project.as_posix()} && "
        "whence -w rayexp >/dev/null && "
        "whence -w _rayexp_completion"
    )
    completed = subprocess.run(
        ["zsh", "-lc", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "_rayexp_completion: function" in completed.stdout


def test_zsh_completion_suggests_project_experiments(rayexp_project: Path, tmp_path: Path):
    _require_shell("zsh")
    repo_root = _repo_root()
    shell_init_script = repo_root / "scripts" / "rayexp-shell-init.sh"
    command = (
        f"source {shell_init_script.as_posix()} && "
        f"export RAYEXP_PROJECT_DIR={rayexp_project.as_posix()} && "
        "COMP_WORDS=(rayexp run exp) && "
        "COMP_CWORD=2 && "
        "COMPREPLY=() && "
        "_rayexp_completion && "
        "print -l -- \"${COMPREPLY[@]}\""
    )
    completed = subprocess.run(
        ["zsh", "-lc", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "run" in completed.stdout.splitlines()


def test_zsh_bash_compat_completion_handles_relative_yaml_without_mapfile_errors(rayexp_project: Path, tmp_path: Path):
    _require_shell("zsh")
    repo_root = _repo_root()
    shell_init_script = repo_root / "scripts" / "rayexp-shell-init.sh"
    command = (
        f"source {shell_init_script.as_posix()} && "
        f"export RAYEXP_PROJECT_DIR={rayexp_project.as_posix()} && "
        "_rayexp_complete_relative_yaml experiments exp && "
        "printf 'DIR=%s\n' \"${COMPREPLY[@]}\" && "
        "_rayexp_complete_relative_yaml experiments experiments/tr && "
        "printf 'FILE=%s\n' \"${COMPREPLY[@]}\""
    )
    completed = subprocess.run(
        ["zsh", "-lc", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "DIR=experiments/" in completed.stdout.splitlines()
    assert "FILE=experiments/train_demo.yaml" in completed.stdout.splitlines()
    assert "mapfile" not in completed.stderr
    assert "shopt" not in completed.stderr


def test_shell_init_script_registers_fish_completion(rayexp_project: Path, tmp_path: Path):
    _require_shell("fish")
    repo_root = _repo_root()
    shell_init_script = repo_root / "scripts" / "rayexp-shell-init.fish"
    command = (
        f"source {shell_init_script.as_posix()}; "
        f"set -gx RAYEXP_PROJECT_DIR {rayexp_project.as_posix()}; "
        "type -q rayexp; and functions -q __rayexp_fish_complete; and echo FISH_OK"
    )
    completed = subprocess.run(
        ["fish", "-c", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "FISH_OK" in completed.stdout


def test_fish_completion_suggests_project_experiments(rayexp_project: Path, tmp_path: Path):
    _require_shell("fish")
    repo_root = _repo_root()
    shell_init_script = repo_root / "scripts" / "rayexp-shell-init.fish"
    command = (
        f"source {shell_init_script.as_posix()}; "
        f"set -gx RAYEXP_PROJECT_DIR {rayexp_project.as_posix()}; "
        "complete -C 'rayexp run exp'"
    )
    completed = subprocess.run(
        ["fish", "-c", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "experiments/train_demo.yaml" in completed.stdout.splitlines()


def test_fish_activation_exposes_project_and_command(rayexp_project: Path, tmp_path: Path):
    _require_shell("fish")
    repo_root = _repo_root()
    activate_script = repo_root / "scripts" / "rayexp-activate.fish"
    command = (
        f"source {activate_script.as_posix()} {rayexp_project.as_posix()} >/dev/null; "
        "type -q rayexp; and echo CMD_OK; "
        "echo PROJECT=$RAYEXP_PROJECT_DIR"
    )
    completed = subprocess.run(
        ["fish", "-c", command],
        cwd=tmp_path.as_posix(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "CMD_OK" in completed.stdout
    assert f"PROJECT={rayexp_project.as_posix()}" in completed.stdout
