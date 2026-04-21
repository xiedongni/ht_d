from __future__ import annotations

from pathlib import Path

from src.config_templates import build_config_from_template, build_template_ui_schema, describe_config_template, list_config_templates
from tests.test_http_storage_workflow import _run_file_server


def test_config_template_registry_only_exposes_slot_based_module_templates(tmp_path: Path):
    items = list_config_templates()
    names = {item["name"] for item in items}

    assert "env_satellite_graph_chase" in names
    assert "training_rllib_ppo" in names
    assert "training_rllib_dqn" in names
    assert "training_rllib_ppo_multi_agent" in names
    assert "training_rllib_sac" in names
    assert "storage_http_file_server" in names
    assert all(item["slot"] for item in items)
    assert all("kind" not in item for item in items)

    detail = describe_config_template("training_rllib_ppo_multi_agent")
    assert detail["slot"] == "training"
    assert detail["target"]["module"] == "src.impl.rllib_rl"
    assert detail["target"]["name"] == "RLlibRL"
    assert detail["default_config"]["rllib"]["multi_agent"]["enabled"] is True
    assert "use_gae" in detail["schema"]["fields"]
    assert "rllib" in detail["schema"]["fields"]
    assert detail["schema"]["fields"]["rllib"]["fields"]["multi_agent"]["fields"]["enabled"]["type"] == "boolean"

    built = build_config_from_template(
        "training_rllib_ppo_multi_agent",
        overrides={
            "checkpoint_dir": (tmp_path / "checkpoints").as_posix(),
            "total_timesteps": 32,
        },
    )
    assert built["algorithm"] == "PPO"
    assert built["checkpoint_dir"] == (tmp_path / "checkpoints").as_posix()
    assert built["total_timesteps"] == 32


def test_config_template_can_be_resolved_by_module_and_component_name():
    detail = describe_config_template(
        slot="environment",
        module="src.envs.ob_gym_multi_satellite",
        class_name="MultiAgentOrbitalSatelliteGraphEnv",
    )

    assert detail["name"] == "env_satellite_graph_chase"
    assert detail["target"]["component"] == "MultiAgentOrbitalSatelliteGraphEnv"

    training_items = list_config_templates(
        slot="training",
        module="src.impl.rllib_rl",
        component_name="RLlibRL",
    )
    training_names = {item["name"] for item in training_items}
    assert "training_rllib_ppo" in training_names
    assert "training_rllib_dqn" in training_names
    assert "training_rllib_ppo_multi_agent" in training_names
    assert "training_rllib_sac" in training_names

    ppo_items = list_config_templates(
        slot="training",
        module="src.impl.rllib_rl",
        component_name="RLlibRL",
        filters={"algorithm": "PPO"},
    )
    assert "training_rllib_sac" not in {item["name"] for item in ppo_items}
    assert {item["name"] for item in ppo_items} == {"training_rllib_ppo", "training_rllib_ppo_multi_agent"}

    sac_detail = describe_config_template(
        slot="training",
        module="src.impl.rllib_rl",
        component_name="RLlibRL",
        filters={"algorithm": "SAC"},
    )
    assert sac_detail["name"] == "training_rllib_sac"
    assert sac_detail["filter_values"]["algorithm"] == "SAC"


def test_storage_template_contains_path_constraints():
    detail = describe_config_template("storage_http_file_server")
    assert detail["slot"] == "storage"
    assert detail["replaceable"] is False
    assert detail["schema"]["fields"]["root_dir"]["path_spec_display"] == "single:directory"
    assert detail["schema"]["fields"]["inputs"]["items"]["fields"]["paths"]["items"]["path_spec_display"] == (
        "single:file_or_directory"
    )


def test_template_ui_schema_can_report_candidates_and_selected_form():
    ambiguous = build_template_ui_schema(
        slot="training",
        module="src.impl.rllib_rl",
        component_name="RLlibRL",
    )
    assert ambiguous["selection"]["resolved"] is False
    assert ambiguous["selection"]["ambiguous"] is True
    assert ambiguous["selection"]["candidate_count"] >= 3
    filter_paths = {item["path"] for item in ambiguous["selection"]["filter_options"]}
    assert "algorithm" in filter_paths

    selected = build_template_ui_schema(
        slot="training",
        module="src.impl.rllib_rl",
        component_name="RLlibRL",
        filters={"algorithm": "SAC"},
    )
    assert selected["selection"]["resolved"] is True
    assert selected["selection"]["selected_template"]["name"] == "training_rllib_sac"
    assert selected["form"]["template"]["target"]["algorithm"] == "SAC"
    assert selected["form"]["defaults"]["algorithm"] == "SAC"
    required_paths = {item["path"] for item in selected["form"]["required_fields"]}
    optional_paths = {item["path"] for item in selected["form"]["optional_fields"]}
    assert "module" not in required_paths
    assert "module" in optional_paths
    assert "training_intensity" in optional_paths

    ppo_multi_agent = build_template_ui_schema(
        slot="training",
        module="src.impl.rllib_rl",
        component_name="RLlibRL",
        filters={"algorithm": "PPO", "rllib.multi_agent.enabled": True},
    )
    assert ppo_multi_agent["selection"]["resolved"] is True
    assert ppo_multi_agent["selection"]["selected_template"]["name"] == "training_rllib_ppo_multi_agent"
    enabled_field = ppo_multi_agent["form"]["fields"]["rllib"]["fields"]["multi_agent"]["fields"]["enabled"]
    assert enabled_field["has_default"] is True
    assert enabled_field["required"] is False


def test_template_can_be_described_from_http_source_and_storage_root(tmp_path: Path):
    template_root = tmp_path / "template_file_server"
    with _run_file_server(template_root) as (base_url, server_root):
        local_template = server_root / "templates" / "remote_env_template.yaml"
        local_template.parent.mkdir(parents=True, exist_ok=True)
        local_template.write_text(
            "\n".join(
                [
                    "name: remote_env_template",
                    "slot: environment",
                    "title: 远程环境模板",
                    "config_fragment:",
                    "  module: src.testing.dummy_env",
                    "  class: TinyCounterEnv",
                    "  max_episode_steps: 7",
                ]
            ),
            encoding="utf-8",
        )
        detail = describe_config_template(
            template_source="templates/remote_env_template.yaml",
            storage={
                "backend": "http_file_server",
                "root_dir": ".",
                "file_server": {"base_url": base_url},
            },
        )
        built = build_config_from_template(
            template_source="templates/remote_env_template.yaml",
            storage={
                "backend": "http_file_server",
                "root_dir": ".",
                "file_server": {"base_url": base_url},
            },
            overrides={"max_episode_steps": 9},
        )

    assert detail["slot"] == "environment"
    assert detail["default_config"]["class"] == "TinyCounterEnv"
    assert built["max_episode_steps"] == 9


def test_environment_template_is_self_contained_without_external_fragment_path():
    detail = describe_config_template("env_satellite_graph_chase")
    assert "config_fragment_path" not in detail
    assert detail["default_config"]["class"] == "MultiAgentOrbitalSatelliteGraphEnv"
    assert detail["default_config"]["simulation_backend"]["class"] == "OrbitalMechanicsSimulationBackend"


def test_project_ui_schema_prefers_http_project_demo_default_job_template():
    project_dir = Path(__file__).resolve().parents[1] / "examples" / "http_project_demo"

    ui_schema = build_template_ui_schema(project_dir=project_dir.as_posix())

    assert ui_schema["selection"]["resolved"] is True
    assert ui_schema["selection"]["selected_template"]["name"] == "job_http_project_demo_satellite_quick_smoke"
    assert ui_schema["selection"]["selected_template"]["slot"] == "job"

    defaults = ui_schema["form"]["defaults"]
    assert defaults["task"] == "train_and_evaluate"
    assert defaults["training"]["algorithm"] == "PPO"
    assert defaults["environment"]["agents"]["blue_0"]["policy_class"] == "SatelliteGreedyImpulsePolicy"
    assert defaults["environment"]["simulation_ref"] == "satellite_1v1_http_quick_hybrid_smoke_simulation"
    assert "simulation" not in defaults["environment"]
    assert "environment" not in defaults["environment"]
    assert defaults["environment"]["max_episode_steps"] == 24
    assert defaults["environment"]["observation_mode"] == "hybrid"
    assert defaults["environment"]["task"]["type"] == "multi_agent_satellite_capture"
    assert defaults["runtime_extensions"]["workspaces"][0]["uri"] == project_dir.resolve().as_uri()
    assert defaults["runtime_extensions"]["workspaces"][0]["python_paths"] == ["src"]
    assert ui_schema["form_error"] is None
    assert ui_schema["raw_form"] is not None
    raw_defaults = ui_schema["raw_form"]["defaults"]
    assert raw_defaults["environment"]["simulation_ref"] == "satellite_1v1_http_quick_hybrid_smoke_simulation"
    assert raw_defaults["environment"]["task"]["type"] == "multi_agent_satellite_capture"
    assert "environment.max_episode_steps" in {
        item["path"] for item in ui_schema["form"]["optional_fields"]
    }


def test_project_environment_ui_schema_exposes_compiled_simulation_details():
    project_dir = Path(__file__).resolve().parents[1] / "examples" / "http_project_demo"

    ui_schema = build_template_ui_schema(
        project_dir=project_dir.as_posix(),
        template_name="env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
    )

    assert ui_schema["selection"]["resolved"] is True
    assert ui_schema["form_error"] is None
    assert ui_schema["raw_form"] is not None
    assert "simulation" not in ui_schema["raw_form"]["defaults"]

    defaults = ui_schema["form"]["defaults"]
    assert defaults["simulation_ref"] == "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation"
    assert "simulation" not in defaults
    assert defaults["max_episode_steps"] == 8
    assert defaults["observation_mode"] == "sensor_only"
    assert defaults["wrappers"][0]["distribution"] == "gaussian"


def test_project_environment_ui_schema_can_preserve_environment_sections_when_requested():
    project_dir = Path(__file__).resolve().parents[1] / "examples" / "http_project_demo"

    ui_schema = build_template_ui_schema(
        project_dir=project_dir.as_posix(),
        template_name="env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
        preserve_environment_sections=True,
    )

    defaults = ui_schema["form"]["defaults"]
    assert defaults["simulation_ref"] == "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation"
    assert defaults["simulation"]["max_episode_steps"] == 8
    assert defaults["simulation"]["observation_mode"] == "sensor_only"
    assert "max_episode_steps" in defaults


def test_project_template_catalog_covers_satellite_training_and_evaluation_variants():
    project_dir = Path(__file__).resolve().parents[1] / "examples" / "http_project_demo"

    items = list_config_templates(project_dir=project_dir.as_posix())
    project_items = [item for item in items if item.get("source_type") == "project"]

    slot_names = {}
    for item in project_items:
        slot_names.setdefault(item["slot"], set()).add(item["name"])

    assert {
        "job_http_project_demo_satellite_quick_smoke",
        "job_http_project_demo_satellite_train_quick_smoke",
        "job_http_project_demo_satellite_evaluate_checkpoint",
    }.issubset(slot_names["job"])
    assert {
        "training_http_project_demo_satellite_ppo_quick_smoke",
        "training_http_project_demo_satellite_ppo_noise_smoke",
        "training_http_project_demo_satellite_ppo_step_trace_demo",
        "training_http_project_demo_satellite_ppo_sensor_only_sparse_lstm",
        "training_http_project_demo_satellite_ppo_sensor_only_sparse_lstm_curiosity",
    }.issubset(slot_names["training"])
    assert {
        "env_http_project_demo_satellite_quick_smoke",
        "env_http_project_demo_satellite_sensor_only_sparse",
        "env_http_project_demo_satellite_sensor_only_sparse_noise",
        "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
        "env_http_project_demo_satellite_sensor_only_sparse_curriculum_stage1",
        "env_http_project_demo_satellite_sensor_only_sparse_curriculum_stage2_mid",
        "env_http_project_demo_satellite_step_trace",
        "env_http_project_demo_satellite_remote_capture_easy",
        "env_http_project_demo_satellite_reward_study_capture",
        "env_http_project_demo_satellite_reward_study_guidance",
        "env_http_project_demo_satellite_reward_study_sparse",
    }.issubset(slot_names["environment"])
    assert {
        "simulation_http_project_demo_satellite_quick_smoke",
        "simulation_http_project_demo_satellite_sensor_only_sparse",
        "simulation_http_project_demo_satellite_sensor_only_sparse_noise",
        "simulation_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
        "simulation_http_project_demo_satellite_sensor_only_sparse_curriculum_stage1",
        "simulation_http_project_demo_satellite_sensor_only_sparse_curriculum_stage2_mid",
        "simulation_http_project_demo_satellite_step_trace",
        "simulation_http_project_demo_satellite_remote_capture_easy",
        "simulation_http_project_demo_satellite_reward_study_capture",
        "simulation_http_project_demo_satellite_reward_study_guidance",
        "simulation_http_project_demo_satellite_reward_study_sparse",
    }.issubset(slot_names["simulation"])
    assert {
        "blue_policy_satellite_greedy_impulse_v1",
        "blue_policy_satellite_hold_v1",
        "blue_policy_satellite_random_impulse_v1",
        "blue_policy_satellite_tangential_escape_v1",
        "blue_policy_satellite_velocity_aware_escape_v1",
        "blue_policy_satellite_distance_switch_v1",
        "blue_policy_satellite_greedy_tangential_mixture_v1",
        "blue_policy_satellite_zigzag_escape_v1",
    }.issubset(slot_names["blue_policy"])
    assert {"task_http_project_demo_satellite_capture_eval"} == slot_names["task"]

    evaluate_job = describe_config_template(
        "job_http_project_demo_satellite_evaluate_checkpoint",
        project_dir=project_dir.as_posix(),
    )
    assert evaluate_job["default_config"]["task"] == "evaluate"
    assert evaluate_job["schema"]["fields"]["model_path"]["path_spec_display"] == "single:file"

    noise_env = describe_config_template(
        "env_http_project_demo_satellite_sensor_only_sparse_noise",
        project_dir=project_dir.as_posix(),
    )
    assert noise_env["default_config"]["simulation_ref"] == "satellite_1v1_sensor_only_sparse_noise_simulation"

    gaussian_env = describe_config_template(
        "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
        project_dir=project_dir.as_posix(),
    )
    assert gaussian_env["default_config"]["wrappers"][0]["distribution"] == "gaussian"
    assert (
        gaussian_env["default_config"]["simulation_ref"]
        == "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation"
    )

    gaussian_simulation = describe_config_template(
        "simulation_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
        project_dir=project_dir.as_posix(),
    )
    assert gaussian_simulation["default_config"]["max_episode_steps"] == 8
