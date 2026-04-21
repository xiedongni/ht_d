from __future__ import annotations

from pathlib import Path

import textwrap


def test_render_experiment_expands_sweep_variants(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "train_sweep.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_sweep

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              sweep:
                training.total_timesteps:
                  kind: values
                  values: [2048, 4096]
                environment.task.reward.capture_bonus:
                  kind: range
                  start: 10
                  stop: 20
                  step: 10
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert rendered["submitted_config"]["training"]["total_timesteps"] == 2048
    assert rendered["effective_config"]["environment"]["task"]["reward"]["capture_bonus"] == 10
    assert rendered["sweep"]["enabled"] is True
    assert rendered["sweep"]["variant_count"] == 4
    assert [item["path"] for item in rendered["sweep"]["dimensions"]] == [
        "training.total_timesteps",
        "environment.task.reward.capture_bonus",
    ]
    assert len(rendered["variants"]) == 4

    values = [
        (
            variant["submitted_config"]["training"]["total_timesteps"],
            variant["effective_config"]["environment"]["task"]["reward"]["capture_bonus"],
        )
        for variant in rendered["variants"]
    ]
    assert values == [
        (2048, 10),
        (2048, 20),
        (4096, 10),
        (4096, 20),
    ]
    assert rendered["variants"][0]["sweep_values"] == {
        "training.total_timesteps": 2048,
        "environment.task.reward.capture_bonus": 10,
    }


def test_render_experiment_supports_list_valued_sweep_candidates(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "train_sweep_list_values.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_sweep_list_values

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              sweep:
                environment.task.observation.components:
                  kind: values
                  values:
                    - [relative_state, action_mask]
                    - [sensor_tracks, action_mask]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert rendered["sweep"]["variant_count"] == 2
    assert rendered["variants"][0]["effective_config"]["environment"]["task"]["observation"]["components"] == [
        "relative_state",
        "action_mask",
    ]
    assert rendered["variants"][1]["effective_config"]["environment"]["task"]["observation"]["components"] == [
        "sensor_tracks",
        "action_mask",
    ]


def test_render_experiment_emits_project_parallelism_guard_warnings(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    (rayexp_project / ".rayexp" / "project.yaml").write_text(
        textwrap.dedent(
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
              runtime_guards:
                parallelism:
                  enabled: true
                  mode: warn
                  max_estimated_inner_workers: 16
                  max_estimated_total_workers: 24
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    (rayexp_project / "configs" / "environments" / "heavy_parallel_env.yaml").write_text(
        textwrap.dedent(
            """
            name: heavy_parallel_env

            environment:
              module: src.envs.ob_gym_multi_satellite
              class: MultiAgentOrbitalSatelliteGraphEnv
              use_compute_graph_proxy: true
              propagation_backend: ray_actors
              propagation_workers: 4
              num_red: 1
              num_blue: 1
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    experiment_path = rayexp_project / "experiments" / "train_parallel_guard.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_parallel_guard

            experiment:
              task: train
              environment: heavy_parallel_env
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              training:
                rllib:
                  num_env_runners: 8
                  num_envs_per_env_runner: 2
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert len(rendered["warnings"]) == 2
    assert rendered["errors"] == []
    assert rendered["resolved_runtime"]["parallelism_guard"]["estimated_inner_workers"] == 32
    assert rendered["resolved_runtime"]["parallelism_guard"]["estimated_total_workers"] == 41
    assert "estimated inner Ray workers 32 exceeds limit 16" in rendered["warnings"][0]


def test_list_configs_includes_blue_policy_modules(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    listed = ConfigService().list_configs(rayexp_project)

    assert "blue_policies" in listed["modules"]
    assert listed["modules"]["blue_policies"] == ["greedy_escape_v1", "second_blue_only"]


def test_render_experiment_supports_export_name_refs_across_groups(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    simulation_path = rayexp_project / "configs" / "simulations" / "satellite_simulation_file.yaml"
    simulation_path.write_text(
        textwrap.dedent(
            """
            export_name: exported_satellite_sim

            simulation:
              backend: orbital_satellite
              time:
                dt: 30
                max_episode_steps: 16
              num_blue: 1
              blue_names: [blue_0]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    environment_path = rayexp_project / "configs" / "environments" / "satellite_environment_file.yaml"
    environment_path.write_text(
        textwrap.dedent(
            """
            export_name: exported_satellite_env

            environment:
              module: src.envs.ob_gym_multi_satellite
              class: MultiAgentOrbitalSatelliteGraphEnv
            simulation_ref: exported_satellite_sim
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    experiment_path = rayexp_project / "experiments" / "train_exported_refs.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_exported_refs

            experiment:
              task: train
              environment: exported_satellite_env
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)
    listed = ConfigService().list_configs(rayexp_project)

    assert rendered["submitted_config"]["environment"]["simulation"]["time"]["max_episode_steps"] == 16
    assert listed["modules"]["simulations"] == ["exported_satellite_sim", "orbital_satellite_base"]
    assert listed["modules"]["environments"] == ["exported_satellite_env", "orbital_satellite_base"]


def test_duplicate_export_name_reports_clear_error(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    (rayexp_project / "configs" / "blue_policies" / "conflicting_alias_source.yaml").write_text(
        textwrap.dedent(
            """
            export_name: duplicate_blue_ref

            blue_policy:
              selector:
                side: blue
                mode: all
              module: src.testing.dummy_policy
              class: ScaleObservationPolicy
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (rayexp_project / "configs" / "blue_policies" / "duplicate_blue_ref.yaml").write_text(
        textwrap.dedent(
            """
            blue_policy:
              selector:
                side: blue
                mode: all
              module: src.testing.dummy_policy
              class: ScaleObservationPolicy
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    experiment_path = rayexp_project / "experiments" / "duplicate_blue_policy_ref.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: duplicate_blue_policy_ref

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              blue_policy: duplicate_blue_ref
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    try:
        ConfigService().render_experiment(rayexp_project, experiment_path)
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("expected duplicate export_name conflict to raise ValueError")

    assert "duplicate ref 'duplicate_blue_ref'" in message
    assert "config group 'blue_policies'" in message


def test_render_experiment_resolves_relative_experiment_path_from_project_root(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    rendered = ConfigService().render_experiment(rayexp_project, "experiments/train_demo.yaml")

    assert rendered["submitted_config"]["task"] == "train"
    assert rendered["submitted_config"]["environment"]["module"] == "src.envs.ob_gym_multi_satellite"


def test_render_experiment_materializes_blue_policy_agents(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "train_with_blue_policy.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_with_blue_policy

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              blue_policy: greedy_escape_v1
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    agents = rendered["submitted_config"]["environment"]["agents"]
    assert sorted(agents) == ["blue_0", "blue_1"]
    assert agents["blue_0"]["module"] == "src.impl.basic_policy"
    assert agents["blue_0"]["class"] == "BasicPolicy"
    assert agents["blue_0"]["policy_module"] == "src.testing.dummy_policy"
    assert agents["blue_0"]["policy_class"] == "ScaleObservationPolicy"
    assert agents["blue_0"]["parameters"]["scale"] == 2.0
    assert "blue_policy" not in rendered["submitted_config"]
    assert rendered["effective_config"]["blue_policy"]["module"] == "src.testing.dummy_policy"


def test_render_experiment_supports_blue_policy_name_selector(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "train_with_selected_blue_policy.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_with_selected_blue_policy

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              blue_policy: second_blue_only
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    agents = rendered["submitted_config"]["environment"]["agents"]
    assert sorted(agents) == ["blue_1"]
    assert agents["blue_1"]["parameters"] == {"scale": 3.0, "offset": 1.0}


def test_render_experiment_reapplies_blue_policy_after_sweep(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "train_blue_policy_sweep.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_blue_policy_sweep

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              blue_policy: greedy_escape_v1
              sweep:
                blue_policy.params.scale:
                  kind: values
                  values: [0.5, 1.5]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert rendered["sweep"]["variant_count"] == 2
    scales = [
        variant["submitted_config"]["environment"]["agents"]["blue_0"]["parameters"]["scale"]
        for variant in rendered["variants"]
    ]
    assert scales == [0.5, 1.5]
    assert rendered["variants"][0]["effective_config"]["blue_policy"]["params"]["scale"] == 0.5


def test_render_experiment_supports_blue_policy_ref_sweep(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "train_blue_policy_ref_sweep.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_blue_policy_ref_sweep

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              sweep:
                blue_policy_ref:
                  kind: values
                  values: [greedy_escape_v1, second_blue_only]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert rendered["sweep"]["variant_count"] == 2
    assert rendered["variants"][0]["effective_config"]["blue_policy_ref"] == "greedy_escape_v1"
    assert rendered["variants"][1]["effective_config"]["blue_policy_ref"] == "second_blue_only"

    first_agents = rendered["variants"][0]["submitted_config"]["environment"]["agents"]
    second_agents = rendered["variants"][1]["submitted_config"]["environment"]["agents"]

    assert sorted(first_agents) == ["blue_0", "blue_1"]
    assert sorted(second_agents) == ["blue_1"]
    assert first_agents["blue_0"]["parameters"] == {"scale": 2.0}
    assert second_agents["blue_1"]["parameters"] == {"scale": 3.0, "offset": 1.0}


def test_validate_experiment_reports_missing_blue_policy_ref_in_sweep(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "invalid_blue_policy_ref_sweep.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_blue_policy_ref_sweep

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              sweep:
                blue_policy_ref:
                  kind: values
                  values: [greedy_escape_v1, missing_blue_policy]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    result = ConfigService().validate_experiment(rayexp_project, experiment_path)

    assert result["valid"] is False
    assert any("experiment.sweep.blue_policy_ref failed to load module 'missing_blue_policy'" in item for item in result["errors"])


def test_validate_experiment_reports_missing_blue_policy_reference(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "invalid_blue_policy.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_blue_policy

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              blue_policy: missing_blue_policy
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    result = ConfigService().validate_experiment(rayexp_project, experiment_path)

    assert result["valid"] is False
    assert any("experiment.blue_policy" in item for item in result["errors"])


def test_validate_experiment_reports_invalid_sweep_spec(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "invalid_sweep.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_sweep

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              sweep:
                training.total_timesteps: [4096]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    result = ConfigService().validate_experiment(rayexp_project, experiment_path)

    assert result["valid"] is False
    assert any("experiment.sweep.training.total_timesteps" in item for item in result["errors"])
    assert any("list-style sweep specs are no longer supported" in item for item in result["errors"])
    assert any("{kind: values, values: [200000, 400000]}" in item for item in result["errors"])


def test_validate_experiment_reports_nested_sweep_wrapper_hint(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "invalid_nested_sweep.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_nested_sweep

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              sweep:
                training.total_timesteps:
                  sweep:
                    kind: values
                    values: [2048, 4096]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    result = ConfigService().validate_experiment(rayexp_project, experiment_path)

    assert result["valid"] is False
    assert any("experiment.sweep.training.total_timesteps" in item for item in result["errors"])
    assert any("nested 'sweep' wrappers are no longer supported" in item for item in result["errors"])


def test_validate_experiment_reports_missing_task_reference(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "invalid_train.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_train

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: missing_task
              algorithm: rllib_ppo
              storage: local_default
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    result = ConfigService().validate_experiment(rayexp_project, experiment_path)

    assert result["valid"] is False
    assert result["warnings"] == []
    assert any("task_definition" in item for item in result["errors"])
    assert any("missing_task" in item for item in result["errors"])


def test_render_experiment_combines_system_module_and_task_layers(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    rendered = ConfigService().render_experiment(
        rayexp_project,
        rayexp_project / "experiments" / "train_demo.yaml",
    )

    assert set(rendered) >= {
        "submitted_config",
        "effective_config",
        "resolved_runtime",
        "artifact_plan",
        "bundle_preview",
    }

    submitted = rendered["submitted_config"]
    assert submitted["task"] == "train"
    assert submitted["ray"]["address"] == "ray://127.0.0.1:10001"
    assert submitted["job_store"]["root_dir"] == (rayexp_project / "artifacts" / "job_store").resolve().as_posix()
    assert rendered["resolved_runtime"]["job_store"]["index"]["root_dir"] == (
        rayexp_project / "artifacts" / "job_store" / "index"
    ).resolve().as_posix()


def test_render_experiment_keeps_object_storage_job_store_prefixes(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        (
            "project:\n"
            "  name: rayexp-demo\n\n"
            "system:\n"
            "  execution:\n"
            "    mode: direct\n"
            "  ray:\n"
            "    mode: remote\n"
            "    address: ray://127.0.0.1:10001\n"
            "  job_store:\n"
            "    enabled: true\n"
            "    backend: minio\n"
            "    bucket: demo-bucket\n"
            "    root_dir: rayexp/job-store\n"
            "    local_cache_dir: ./artifacts/cache/job_store\n"
            "    s3:\n"
            "      endpoint_url: http://127.0.0.1:9000\n"
            "      access_key_id: minioadmin\n"
            "      secret_access_key: minioadmin\n"
            "  artifact_storage:\n"
            "    enabled: true\n"
            "    backend: filesystem\n"
            "    root_dir: ./artifacts/persisted\n"
            "  artifact_policy:\n"
            "    mode: local_cache_and_remote_persist\n"
        ),
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(
        rayexp_project,
        rayexp_project / "experiments" / "train_demo.yaml",
    )
    submitted = rendered["submitted_config"]

    assert submitted["job_store"]["root_dir"] == "rayexp/job-store"
    assert submitted["job_store"]["bucket"] == "demo-bucket"
    assert submitted["job_store"]["local_cache_dir"] == (
        rayexp_project / "artifacts" / "cache" / "job_store"
    ).resolve().as_posix()
    assert submitted["training"]["module"] == "src.impl.rllib_rl"
    assert submitted["training"]["name"] == "RLlibRL"
    assert submitted["training"]["algorithm"] == "PPO"
    assert submitted["storage"]["backend"] == "filesystem"
    assert submitted["storage"]["root_dir"] == (rayexp_project / "artifacts" / "exported").resolve().as_posix()
    assert submitted["runtime_extensions"]["workspaces"][0]["uri"] == rayexp_project.resolve().as_uri()
    assert submitted["runtime_extensions"]["workspaces"][0]["python_paths"] == ["src"]
    assert submitted["runtime_extensions"]["workspaces"][0]["runtime_env"]["working_dir"] is True

    assert submitted["environment"]["module"] == "src.envs.ob_gym_multi_satellite"
    assert submitted["environment"]["class"] == "MultiAgentOrbitalSatelliteGraphEnv"
    assert submitted["environment"]["environment"]["module"] == "src.envs.ob_gym_multi_satellite"
    assert submitted["environment"]["simulation_ref"] == "orbital_satellite_base"
    assert submitted["environment"]["simulation"]["backend"] == "orbital_satellite"
    assert submitted["environment"]["simulation"]["time"]["dt"] == 60
    assert submitted["environment"]["task"]["type"] == "multi_agent_chase"
    assert submitted["environment"]["task"]["observation"]["mode"] == "sensor_only"
    assert submitted["environment"]["task"]["reward"]["capture_bonus"] == 20.0
    assert submitted["environment"]["task"]["success"]["capture_distance_m"] == 500.0

    resolved_runtime = rendered["resolved_runtime"]
    assert resolved_runtime["execution"]["mode"] == "direct"
    assert resolved_runtime["ray"]["mode"] == "remote"
    assert resolved_runtime["ray"]["address"] == "ray://127.0.0.1:10001"


def test_render_experiment_accepts_self_contained_environment_without_simulation(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    environment_path = rayexp_project / "configs" / "environments" / "self_contained_env.yaml"
    environment_path.write_text(
        textwrap.dedent(
            """
            name: self_contained_env

            environment:
              module: demo_ext.demo_env
              class: DemoCounterEnv
              backend: demo_counter
              multi_agent_env: false
              training_agent_key: red_0
              max_episode_steps: 4
              reward_bonus: 0.25
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    experiment_path = rayexp_project / "experiments" / "train_self_contained.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_self_contained

            experiment:
              task: train
              environment: self_contained_env
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    submitted_env = rendered["submitted_config"]["environment"]
    assert submitted_env["module"] == "demo_ext.demo_env"
    assert submitted_env["class"] == "DemoCounterEnv"
    assert submitted_env["environment"]["backend"] == "demo_counter"
    assert submitted_env["simulation"] == {}
    assert "simulation_ref" not in submitted_env


def test_validate_experiment_reports_missing_simulation_reference(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    environment_path = rayexp_project / "configs" / "environments" / "broken_env.yaml"
    environment_path.write_text(
        textwrap.dedent(
            """
            name: broken_env

            environment:
              module: src.envs.ob_gym_multi_satellite
              class: MultiAgentOrbitalSatelliteGraphEnv
            simulation_ref: missing_simulation
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    experiment_path = rayexp_project / "experiments" / "invalid_missing_simulation.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_missing_simulation

            experiment:
              task: train
              environment: broken_env
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    result = ConfigService().validate_experiment(rayexp_project, experiment_path)

    assert result["valid"] is False
    assert any("failed to load simulation module 'missing_simulation'" in item for item in result["errors"])


def test_validate_experiment_reports_missing_environment_entry(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    environment_path = rayexp_project / "configs" / "environments" / "invalid_env.yaml"
    environment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_env

            simulation:
              module: demo_ext.demo_env
              class: DemoCounterEnv
              backend: demo_counter
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    experiment_path = rayexp_project / "experiments" / "invalid_env_entry.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: invalid_env_entry

            experiment:
              task: train
              environment: invalid_env
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    result = ConfigService().validate_experiment(rayexp_project, experiment_path)

    assert result["valid"] is False
    assert any("must define an 'environment' mapping" in item for item in result["errors"])


def test_render_experiment_supports_http_environment_refs(rayexp_project: Path, monkeypatch):
    from src.application.services.config_service import ConfigService
    import src.application.services.config_ref_service as config_ref_service_module

    remote_environment_path = rayexp_project / "remote" / "http_environment.yaml"
    remote_environment_path.parent.mkdir(parents=True, exist_ok=True)
    remote_environment_path.write_text(
        textwrap.dedent(
            """
            name: remote_http_environment

            environment:
              module: src.envs.ob_gym_multi_satellite
              class: MultiAgentOrbitalSatelliteGraphEnv
              training_agent_key: red_0
            simulation_ref: orbital_satellite_base
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    experiment_path = rayexp_project / "experiments" / "train_http_environment.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_http_environment

            experiment:
              task: train
              environment: https://example.com/configs/http_environment.yaml
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    calls = []
    monkeypatch.setattr(
        config_ref_service_module,
        "materialize_http_artifact",
        lambda url, cache_dir: calls.append((url, Path(cache_dir))) or remote_environment_path.as_posix(),
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert len(calls) >= 1
    assert set(calls) == {
        ("https://example.com/configs/http_environment.yaml", rayexp_project / ".rayexp" / "cache" / "config_refs")
    }
    assert rendered["submitted_config"]["environment"]["module"] == "src.envs.ob_gym_multi_satellite"
    assert rendered["submitted_config"]["environment"]["training_agent_key"] == "red_0"


def test_render_experiment_supports_object_storage_environment_refs(rayexp_project: Path, monkeypatch):
    from src.application.services.config_service import ConfigService
    from src.application.services.config_ref_service import ConfigRefService
    import src.application.services.config_ref_service as config_ref_service_module

    remote_environment_path = rayexp_project / "remote" / "s3_environment.yaml"
    remote_environment_path.parent.mkdir(parents=True, exist_ok=True)
    remote_environment_path.write_text(
        textwrap.dedent(
            """
            name: remote_s3_environment

            environment:
              module: src.envs.ob_gym_multi_satellite
              class: MultiAgentOrbitalSatelliteGraphEnv
              training_agent_key: red_1
            simulation_ref: orbital_satellite_base
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    experiment_path = rayexp_project / "experiments" / "train_s3_environment.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_s3_environment

            experiment:
              task: train
              environment: s3://demo-bucket/configs/s3_environment.yaml
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    calls = []
    monkeypatch.setattr(
        ConfigRefService,
        "_iter_object_storage_candidates",
        lambda self, project, system_config: iter([{"backend": "s3", "bucket": "demo-bucket"}]),
    )
    monkeypatch.setattr(
        config_ref_service_module,
        "materialize_object_storage_artifact",
        lambda uri, storage_cfg, cache_dir: calls.append((uri, storage_cfg, Path(cache_dir))) or remote_environment_path.as_posix(),
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert len(calls) >= 1
    assert all(call[0] == "s3://demo-bucket/configs/s3_environment.yaml" for call in calls)
    assert all(call[1] == {"backend": "s3", "bucket": "demo-bucket"} for call in calls)
    assert all(call[2] == rayexp_project / ".rayexp" / "cache" / "config_refs" for call in calls)
    assert rendered["submitted_config"]["environment"]["training_agent_key"] == "red_1"
