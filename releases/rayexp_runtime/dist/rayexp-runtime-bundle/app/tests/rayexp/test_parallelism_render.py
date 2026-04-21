from __future__ import annotations

from pathlib import Path
import textwrap


def test_render_experiment_includes_parallelism_config(rayexp_project: Path):
    from src.application.services.config_service import ConfigService

    experiment_path = rayexp_project / "experiments" / "train_parallel.yaml"
    experiment_path.write_text(
        textwrap.dedent(
            """
            name: train_parallel

            experiment:
              task: train
              environment: orbital_satellite_base
              task_definition: chase_capture
              algorithm: rllib_ppo
              storage: local_default
              parallelism:
                experiment_parallelism: 2
                training_parallelism:
                  num_env_runners: 4
                simulation_parallelism:
                  mode: ray_tasks
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rendered = ConfigService().render_experiment(rayexp_project, experiment_path)

    assert rendered["submitted_config"]["parallelism"]["experiment_parallelism"] == 2
    assert rendered["submitted_config"]["parallelism"]["training_parallelism"]["num_env_runners"] == 4
    assert rendered["resolved_runtime"]["parallelism"]["simulation_parallelism"]["mode"] == "ray_tasks"

