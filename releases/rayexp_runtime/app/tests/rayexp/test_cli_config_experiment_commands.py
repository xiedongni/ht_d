from __future__ import annotations

import io
import json
from pathlib import Path


def test_cli_config_show_and_list_report_project_configs(rayexp_project: Path):
    from src.cli.app import main

    list_stdout = io.StringIO()
    list_code = main(["config", "list", "--json"], cwd=rayexp_project, stdout=list_stdout)
    list_payload = json.loads(list_stdout.getvalue())

    show_stdout = io.StringIO()
    show_code = main(
        ["config", "show", "experiments/train_demo.yaml", "--json"],
        cwd=rayexp_project,
        stdout=show_stdout,
    )
    show_payload = json.loads(show_stdout.getvalue())

    assert list_code == 0
    assert show_code == 0
    assert "orbital_satellite_base" in list_payload["modules"]["simulations"]
    assert "orbital_satellite_base" in list_payload["modules"]["environments"]
    assert "chase_capture" in list_payload["modules"]["tasks"]
    assert "rllib_ppo" in list_payload["modules"]["algorithms"]
    assert "train_demo" in list_payload["experiments"]
    assert show_payload["experiment"]["task_definition"] == "chase_capture"


def test_cli_experiment_list_describe_and_clone(rayexp_project: Path):
    from src.cli.app import main

    list_stdout = io.StringIO()
    list_code = main(["experiment", "list", "--json"], cwd=rayexp_project, stdout=list_stdout)
    list_payload = json.loads(list_stdout.getvalue())

    describe_stdout = io.StringIO()
    describe_code = main(
        ["experiment", "describe", "experiments/train_demo.yaml", "--json"],
        cwd=rayexp_project,
        stdout=describe_stdout,
    )
    describe_payload = json.loads(describe_stdout.getvalue())

    clone_stdout = io.StringIO()
    clone_code = main(
        ["experiment", "clone", "experiments/train_demo.yaml", "train_demo_copy", "--json"],
        cwd=rayexp_project,
        stdout=clone_stdout,
    )
    clone_payload = json.loads(clone_stdout.getvalue())

    assert list_code == 0
    assert describe_code == 0
    assert clone_code == 0
    assert "train_demo" in list_payload["experiments"]
    assert describe_payload["experiment"]["algorithm"] == "rllib_ppo"
    assert clone_payload["target_path"].endswith("experiments/train_demo_copy.yaml")
    assert (rayexp_project / "experiments" / "train_demo_copy.yaml").is_file()
