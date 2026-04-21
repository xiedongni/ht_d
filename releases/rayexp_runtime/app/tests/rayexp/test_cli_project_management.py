from __future__ import annotations

import io
import json
from pathlib import Path
import textwrap


def test_cli_inspect_reports_project_layout(rayexp_project: Path):
    from src.cli.app import main

    stdout = io.StringIO()
    exit_code = main(["inspect", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["project"]["name"] == "rayexp-demo"
    assert payload["layout"]["root_dir"] == rayexp_project.resolve().as_posix()
    assert payload["layout"]["system_config_path"] == (rayexp_project / ".rayexp" / "project.yaml").resolve().as_posix()
    assert "configs/simulations" in payload["layout"]["module_dirs"]
    assert "configs/environments" in payload["layout"]["module_dirs"]
    assert "configs/blue_policies" in payload["layout"]["module_dirs"]
    assert "experiments" in payload["layout"]["top_level_dirs"]


def test_cli_doctor_reports_project_health(rayexp_project: Path):
    from src.cli.app import main

    stdout = io.StringIO()
    exit_code = main(["doctor", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["ok"] is True
    assert payload["checks"]["project_metadata"]["ok"] is True
    assert payload["checks"]["system_config"]["ok"] is True
    assert payload["checks"]["workspace_dirs"]["ok"] is True


def test_cli_env_status_reports_project_ray_service_and_python(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    monkeypatch.setenv("CONDA_DEFAULT_ENV", "marl_ray_310")

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
                service:
                  base_url: http://192.168.99.242:18083
              python:
                conda_env: marl_ray_310
              ray:
                mode: remote
                address: ray://192.168.99.242:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "src.cli.app._ray_status_payload",
        lambda project_dir: {
            "configured_mode": "remote",
            "configured_address": "ray://192.168.99.242:10001",
            "configured_address_reachable": True,
            "configured_client_compatible": True,
            "effective_backend": "remote_cluster",
            "persistent_jobs_supported": True,
            "warnings": [],
        },
    )
    monkeypatch.setattr(
        "src.cli.app._service_health_payload",
        lambda base_url: {
            "reachable": True,
            "base_url": base_url,
            "health": {"status": "ok"},
        },
    )

    stdout = io.StringIO()
    exit_code = main(["env", "status", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["project"]["name"] == "rayexp-demo"
    assert payload["execution"]["mode"] == "service"
    assert payload["service"]["configured"] is True
    assert payload["service"]["health"]["reachable"] is True
    assert payload["ray"]["effective_backend"] == "remote_cluster"
    assert payload["summary"]["ray_connected"] is True
    assert payload["summary"]["overall_status"] == "healthy"


def test_cli_env_status_text_output_is_compact_summary(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    monkeypatch.setattr(
        "src.cli.app._environment_status_payload",
        lambda project_dir: {
            "project": {"name": "rayexp-demo", "root_dir": project_dir.as_posix()},
            "execution": {"mode": "service", "service_base_url": "http://192.168.99.242:18083"},
            "python": {
                "configured_conda_env": "marl_ray_310",
                "current_conda_env": "marl_ray_310",
                "matches_project_preference": True,
            },
            "ray": {
                "effective_backend": "remote_cluster",
                "configured_address": "ray://192.168.99.242:10001",
                "configured_address_reachable": True,
                "configured_client_compatible": True,
                "warnings": [],
            },
            "doctor": {"ok": True, "checks": {}},
            "service": {"configured": True, "health": {"reachable": True}},
            "summary": {
                "project_ok": True,
                "execution_mode": "service",
                "python_matches_project_preference": True,
                "ray_backend": "remote_cluster",
                "ray_connected": True,
                "service_reachable": True,
            },
        },
    )

    stdout = io.StringIO()
    exit_code = main(["env", "status"], cwd=rayexp_project, stdout=stdout)
    text = stdout.getvalue()

    assert exit_code == 0
    assert "overall: healthy" in text
    assert "project: rayexp-demo" in text
    assert "execution_mode: service" in text
    assert "ray_backend: remote_cluster" in text
    assert "service_reachable: True" in text
    assert '"project"' not in text


def test_cli_env_status_check_only_outputs_problem_sections(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    monkeypatch.setattr(
        "src.cli.app._environment_status_payload",
        lambda project_dir: {
            "project": {"name": "rayexp-demo", "root_dir": project_dir.as_posix()},
            "execution": {"mode": "service", "service_base_url": "http://192.168.99.242:18083"},
            "python": {
                "configured_conda_env": "marl_ray_310",
                "current_conda_env": "base",
                "current_executable": "/opt/conda/bin/python",
                "configured_executable": None,
                "matches_project_preference": False,
            },
            "ray": {
                "effective_backend": "remote_cluster",
                "configured_address": "ray://192.168.99.242:10001",
                "configured_address_reachable": True,
                "configured_client_compatible": False,
                "warnings": ["configured address reachable but attach failed"],
            },
            "doctor": {"ok": True, "checks": {}},
            "service": {"configured": True, "health": {"reachable": False, "error": {"message": "timeout"}}},
            "summary": {
                "project_ok": True,
                "execution_mode": "service",
                "python_matches_project_preference": False,
                "ray_backend": "remote_cluster",
                "ray_connected": False,
                "service_reachable": False,
                "overall_status": "misconfigured",
            },
        },
    )

    stdout = io.StringIO()
    exit_code = main(["env", "status", "--check", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["overall"] == "misconfigured"
    assert "python" in payload
    assert "ray" in payload
    assert "service" in payload
    assert payload["issues"]
    assert "doctor" not in payload


def test_cli_project_export_requirements_writes_file(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    output_path = rayexp_project / "requirements.txt"

    class _Completed:
        def __init__(self):
            self.returncode = 0
            self.stdout = "numpy==1.26.4\nray==2.49.0\n"
            self.stderr = ""

    monkeypatch.setattr("src.cli.app.subprocess.run", lambda *args, **kwargs: _Completed())

    stdout = io.StringIO()
    exit_code = main(["project", "export-requirements", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["exported"] is True
    assert payload["output_path"] == output_path.as_posix()
    assert "numpy==1.26.4" in output_path.read_text(encoding="utf-8")


def test_cli_init_creates_new_project_skeleton(tmp_path: Path):
    from src.cli.app import main

    project_dir = tmp_path / "new_project"
    project_dir.mkdir(parents=True, exist_ok=True)

    stdout = io.StringIO()
    exit_code = main(
        [
            "init",
            "--name",
            "demo-init",
            "--mode",
            "service",
            "--service-base-url",
            "http://127.0.0.1:18080",
            "--ray-address",
            "ray://127.0.0.1:10001",
            "--python-conda-env",
            "marl_ray_310",
            "--json",
        ],
        cwd=project_dir,
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["project"]["name"] == "demo-init"
    assert (project_dir / ".rayexp" / "project.yaml").is_file()
    assert (project_dir / "resources" / "default_config" / "environments").is_dir()
    assert (project_dir / "resources" / "default_config" / "simulations").is_dir()
    assert (project_dir / "resources" / "default_config" / "blue_policies").is_dir()
    assert (project_dir / "resources" / "default_config" / "tasks").is_dir()
    assert (project_dir / "resources" / "default_config" / "algorithms").is_dir()
    assert (project_dir / "experiments").is_dir()
    assert (project_dir / "src").is_dir()
    assert (project_dir / "resources").is_dir()
    assert (project_dir / "outputs").is_dir()
    assert (project_dir / "artifacts").is_dir()
    assert (project_dir / "logs").is_dir()

    project_yaml = (project_dir / ".rayexp" / "project.yaml").read_text(encoding="utf-8")
    assert "name: demo-init" in project_yaml
    assert "mode: service" in project_yaml
    assert "base_url: http://127.0.0.1:18080" in project_yaml
    assert "address: ray://127.0.0.1:10001" in project_yaml
    assert "conda_env: marl_ray_310" in project_yaml
    assert "host: 0.0.0.0" in project_yaml


def test_cli_adopt_bootstraps_existing_directory_into_project(tmp_path: Path):
    from src.cli.app import main

    project_dir = tmp_path / "existing_workspace"
    (project_dir / "src").mkdir(parents=True, exist_ok=True)
    (project_dir / "resources").mkdir(parents=True, exist_ok=True)
    (project_dir / "experiments").mkdir(parents=True, exist_ok=True)

    stdout = io.StringIO()
    exit_code = main(
        [
            "adopt",
            "--name",
            "adopted-project",
            "--mode",
            "direct",
            "--ray-address",
            "ray://127.0.0.1:10001",
            "--json",
        ],
        cwd=project_dir,
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["project"]["name"] == "adopted-project"
    assert (project_dir / ".rayexp" / "project.yaml").is_file()
    assert (project_dir / "artifacts").is_dir()
    assert (project_dir / "logs").is_dir()
    assert not (project_dir / "resources" / "default_config").exists()
    project_yaml = (project_dir / ".rayexp" / "project.yaml").read_text(encoding="utf-8")
    assert "persistent_client: true" in project_yaml
    assert "enabled: true" in project_yaml
    assert "root_dir: ./artifacts/job_store" in project_yaml
    assert "root_dir: ./artifacts/job_store/index" in project_yaml


def test_cli_init_http_profile_creates_service_first_project(tmp_path: Path):
    from src.cli.app import main

    project_dir = tmp_path / "http_project"
    project_dir.mkdir(parents=True, exist_ok=True)

    stdout = io.StringIO()
    exit_code = main(
        [
            "init",
            "--name",
            "demo-http",
            "--profile",
            "http",
            "--ray-address",
            "ray://127.0.0.1:10001",
            "--json",
        ],
        cwd=project_dir,
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["project"]["name"] == "demo-http"
    project_yaml = (project_dir / ".rayexp" / "project.yaml").read_text(encoding="utf-8")
    assert (project_dir / "resources" / "default_config" / "environments").is_dir()
    assert "profile: http" in project_yaml
    assert "mode: service" in project_yaml
    assert "base_url: http://127.0.0.1:18083" in project_yaml
    assert "host: 0.0.0.0" in project_yaml
