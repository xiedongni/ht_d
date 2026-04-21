from __future__ import annotations

import textwrap
from pathlib import Path


def _write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def test_render_plan_preserves_bindings_and_defaults_to_sequential(rayexp_project: Path):
    from src.application.services.plan_config_service import PlanConfigService

    plan_path = rayexp_project / "plans" / "demo.yaml"
    _write_yaml(
        plan_path,
        """
        name: demo_plan

        plan:
          outputs:
            final_model_path: ${steps.train.outputs.model_path}
          steps:
            - id: train
              experiment_ref: train_demo.yaml
              outputs:
                model_path: ${artifacts.0.path}
            - id: evaluate
              experiment_ref: train_demo.yaml
              depends_on: [train]
              bindings:
                evaluation.model_path: ${steps.train.outputs.model_path}
        """,
    )

    rendered = PlanConfigService().render_plan(rayexp_project, plan_path)

    assert rendered["valid"] is True
    assert rendered["plan_name"] == "demo_plan"
    assert rendered["step_count"] == 2
    assert rendered["execution"] == {
        "mode": "sequential",
        "max_parallel": 1,
        "fail_fast": True,
        "poll_interval_s": 5.0,
    }
    assert rendered["steps"][1]["bindings"]["evaluation.model_path"] == "${steps.train.outputs.model_path}"
    assert rendered["outputs"]["final_model_path"] == "${steps.train.outputs.model_path}"
    assert rendered["errors"] == []


def test_render_plan_supports_inline_plan_documents(rayexp_project: Path):
    from src.application.services.plan_config_service import PlanConfigService

    inline_plan = {
        "name": "inline_plan",
        "steps": [
            {
                "id": "train",
                "experiment": {
                    "task": "train",
                    "environment": "orbital_satellite_base",
                    "task_definition": "chase_capture",
                    "algorithm": "rllib_ppo",
                    "storage": "local_default",
                },
                "outputs": {
                    "job_id": "${job_id}",
                },
            }
        ],
    }

    rendered = PlanConfigService().render_plan(rayexp_project, plan=inline_plan)

    assert rendered["valid"] is True
    assert rendered["plan_name"] == "inline_plan"
    assert rendered["steps"][0]["experiment_source"] == "inline"
    assert rendered["steps"][0]["experiment_path"].startswith(
        (rayexp_project / ".rayexp" / "cache" / "config_refs" / "inline_experiments").as_posix()
    )
    assert rendered["errors"] == []


def test_validate_plan_reports_missing_dependencies_and_cycles(rayexp_project: Path):
    from src.application.services.plan_config_service import PlanConfigService

    plan_path = rayexp_project / "plans" / "invalid.yaml"
    _write_yaml(
        plan_path,
        """
        name: invalid_plan

        plan:
          execution:
            mode: dag
            max_parallel: 2
          steps:
            - id: first
              experiment_ref: train_demo.yaml
              depends_on: [missing_step, second]
            - id: second
              experiment_ref: train_demo.yaml
              depends_on: [first]
        """,
    )

    result = PlanConfigService().validate_plan(rayexp_project, plan_path)

    assert result["valid"] is False
    assert result["step_count"] == 2
    assert any("depends on missing step(s): missing_step" in item for item in result["errors"])
    assert any("plan dependency cycle detected" in item for item in result["errors"])


def test_render_plan_supports_project_relative_experiment_refs(rayexp_project: Path):
    from src.application.services.plan_config_service import PlanConfigService

    plan_path = rayexp_project / "plans" / "project_relative.yaml"
    _write_yaml(
        plan_path,
        """
        name: project_relative_plan

        plan:
          steps:
            - id: train
              experiment_ref: experiments/train_demo.yaml
        """,
    )

    rendered = PlanConfigService().render_plan(rayexp_project, plan_path)

    assert rendered["valid"] is True
    assert rendered["steps"][0]["experiment_path"] == (rayexp_project / "experiments" / "train_demo.yaml").resolve().as_posix()
    assert rendered["errors"] == []


def test_render_plan_resolves_declared_inputs_and_overrides(rayexp_project: Path):
    from src.application.services.plan_config_service import PlanConfigService

    plan_path = rayexp_project / "plans" / "inputs.yaml"
    _write_yaml(
        plan_path,
        """
        name: inputs_plan

        plan:
          inputs:
            baseline_total_timesteps:
              default: 4096
              description: baseline train steps
            dataset_num_episodes:
              default: 200
          steps:
            - id: train
              experiment_ref: train_demo.yaml
              bindings:
                training.total_timesteps: ${inputs.baseline_total_timesteps}
            - id: collect
              experiment_ref: train_demo.yaml
              depends_on: [train]
              bindings:
                training.num_episodes: ${inputs.dataset_num_episodes}
        """,
    )

    rendered = PlanConfigService().render_plan(
        rayexp_project,
        plan_path,
        inputs={"baseline_total_timesteps": 1024},
    )

    assert rendered["valid"] is True
    assert rendered["inputs"] == {
        "baseline_total_timesteps": 1024,
        "dataset_num_episodes": 200,
    }
    assert rendered["inputs_spec"]["baseline_total_timesteps"]["description"] == "baseline train steps"
    assert rendered["steps"][0]["bindings"]["training.total_timesteps"] == "${inputs.baseline_total_timesteps}"
