from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


def _write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


@pytest.fixture()
def rayexp_project(tmp_path: Path) -> Path:
    project_root = tmp_path / "rayexp_demo"
    project_root.mkdir(parents=True, exist_ok=True)

    _write_yaml(
        project_root / ".rayexp" / "project.yaml",
        """
        project:
          name: rayexp-demo

        system:
          execution:
            mode: direct
          ray:
            mode: remote
            address: ray://127.0.0.1:10001
          job_store:
            enabled: true
            backend: filesystem
            root_dir: ./artifacts/job_store
            index:
              root_dir: ./artifacts/job_store/index
              shard_count: 16
              authoritative: true
          artifact_storage:
            enabled: true
            backend: filesystem
            root_dir: ./artifacts/persisted
          artifact_policy:
            mode: local_cache_and_remote_persist
        """,
    )

    _write_yaml(
        project_root / "configs" / "simulations" / "orbital_satellite_base.yaml",
        """
        name: orbital_satellite_base

        simulation:
          backend: orbital_satellite
          time:
            dt: 60
            max_episode_steps: 64
          num_blue: 2
          blue_names: [blue_0, blue_1]
        """,
    )

    _write_yaml(
        project_root / "configs" / "environments" / "orbital_satellite_base.yaml",
        """
        name: orbital_satellite_base

        environment:
          module: src.envs.ob_gym_multi_satellite
          class: MultiAgentOrbitalSatelliteGraphEnv
        simulation_ref: orbital_satellite_base
        """,
    )

    _write_yaml(
        project_root / "configs" / "tasks" / "chase_capture.yaml",
        """
        name: chase_capture

        task:
          type: multi_agent_chase
          objective: red_capture_blue
          observation:
            mode: sensor_only
          reward:
            capture_bonus: 20.0
          success:
            capture_distance_m: 500.0
        """,
    )

    _write_yaml(
        project_root / "configs" / "blue_policies" / "greedy_escape_v1.yaml",
        """
        name: greedy_escape_v1

        blue_policy:
          selector:
            side: blue
            mode: all
          module: src.testing.dummy_policy
          class: ScaleObservationPolicy
          params:
            scale: 2.0
        """,
    )

    _write_yaml(
        project_root / "configs" / "blue_policies" / "second_blue_only.yaml",
        """
        name: second_blue_only

        blue_policy:
          selector:
            side: blue
            mode: names
            names: [blue_1]
          module: src.testing.dummy_policy
          class: ScaleObservationPolicy
          params:
            scale: 3.0
            offset: 1.0
        """,
    )

    _write_yaml(
        project_root / "configs" / "algorithms" / "rllib_ppo.yaml",
        """
        name: rllib_ppo

        training:
          module: src.impl.rllib_rl
          name: RLlibRL
          algorithm: PPO
          total_timesteps: 4096
          checkpoint_dir: ./outputs/checkpoints
        """,
    )

    _write_yaml(
        project_root / "configs" / "storages" / "local_default.yaml",
        """
        name: local_default

        storage:
          enabled: true
          backend: filesystem
          root_dir: ./artifacts/exported
        """,
    )

    _write_yaml(
        project_root / "experiments" / "train_demo.yaml",
        """
        name: train_demo

        experiment:
          task: train
          environment: orbital_satellite_base
          task_definition: chase_capture
          algorithm: rllib_ppo
          storage: local_default
        """,
    )

    package_root = project_root / "src" / "demo_pkg"
    package_root.mkdir(parents=True, exist_ok=True)
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "policy.py").write_text("POLICY_NAME = 'demo'\n", encoding="utf-8")

    (project_root / "resources" / "bin").mkdir(parents=True, exist_ok=True)
    (project_root / "resources" / "bin" / "demo_tool.sh").write_text("#!/usr/bin/env bash\necho demo\n", encoding="utf-8")
    (project_root / "resources" / "lib").mkdir(parents=True, exist_ok=True)
    (project_root / "resources" / "lib" / "demo.dll").write_bytes(b"demo-dll")
    (project_root / "resources" / "data").mkdir(parents=True, exist_ok=True)
    (project_root / "resources" / "data" / "scenario.json").write_text('{"name":"demo"}\n', encoding="utf-8")
    (project_root / "resources" / "models").mkdir(parents=True, exist_ok=True)
    (project_root / "resources" / "models" / "baseline.zip").write_bytes(b"PK\x03\x04demo")

    for relative_dir in ["outputs", "artifacts", "logs"]:
        (project_root / relative_dir).mkdir(parents=True, exist_ok=True)

    return project_root


@pytest.fixture()
def tiny_rayexp_project(tmp_path: Path) -> Path:
    project_root = tmp_path / "tiny_rayexp_demo"
    project_root.mkdir(parents=True, exist_ok=True)

    _write_yaml(
        project_root / ".rayexp" / "project.yaml",
        """
        project:
          name: tiny-rayexp-demo

        system:
          execution:
            mode: direct
          ray:
            mode: local
          job_store:
            enabled: true
            backend: filesystem
            root_dir: ./artifacts/job_store
            index:
              root_dir: ./artifacts/job_store/index
              shard_count: 16
              authoritative: true
          artifact_storage:
            enabled: true
            backend: filesystem
            root_dir: ./artifacts/persisted
          artifact_policy:
            mode: local_only
        """,
    )

    _write_yaml(
        project_root / "configs" / "environments" / "tiny_counter.yaml",
        """
        name: tiny_counter

        environment:
          module: src.testing.dummy_env
          class: TinyCounterEnv
          multi_agent_env: false
          max_episode_steps: 4
          reward_scale: 1.0
        """,
    )

    _write_yaml(
        project_root / "configs" / "tasks" / "default_task.yaml",
        """
        name: default_task

        task: {}
        """,
    )

    _write_yaml(
        project_root / "configs" / "algorithms" / "tiny_ppo.yaml",
        """
        name: tiny_ppo

        training:
          module: src.impl.rllib_rl
          name: RLlibRL
          algorithm: PPO
          total_timesteps: 1

        run:
          max_steps: 1

        service:
          actor_start_timeout_seconds: 10
          task_handlers:
            run:
              module: tiny_demo.task_handlers
              name: run_service_task_handler
          managed_job_handlers:
            run:
              module: tiny_demo.task_handlers
              name: run_managed_job_handler
        """,
    )

    _write_yaml(
        project_root / "configs" / "storages" / "local_default.yaml",
        """
        name: local_default

        storage:
          enabled: true
          backend: filesystem
          root_dir: ./artifacts/exported
        """,
    )

    _write_yaml(
        project_root / "experiments" / "train_tiny.yaml",
        """
        name: train_tiny

        experiment:
          task: run
          environment: tiny_counter
          task_definition: default_task
          algorithm: tiny_ppo
          storage: local_default
        """,
    )

    for relative_dir in ["outputs", "artifacts", "logs"]:
        (project_root / relative_dir).mkdir(parents=True, exist_ok=True)

    package_root = project_root / "src" / "tiny_demo"
    package_root.mkdir(parents=True, exist_ok=True)
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "runtime_marker.py").write_text(
        "MARKER = 'tiny-demo-runtime-ok'\n",
        encoding="utf-8",
    )
    (package_root / "task_handlers.py").write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            from tiny_demo.runtime_marker import MARKER


            def _payload(source: str, config: dict | None = None) -> dict:
                environment = config.get("environment", {}) if isinstance(config, dict) else {}
                return {
                    "source": source,
                    "marker": MARKER,
                    "environment_class": environment.get("class"),
                    "completed_iterations": 1,
                    "total_iterations": 1,
                }


            def run_service_task_handler(config_dict, logger, evaluate_episode_callback=None):
                del logger, evaluate_episode_callback
                return _payload("service", config_dict)


            def run_managed_job_handler(job):
                return _payload("managed_job", job.config)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    return project_root
