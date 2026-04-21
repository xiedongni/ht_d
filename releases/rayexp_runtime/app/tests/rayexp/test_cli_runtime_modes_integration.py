from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import src.http_service as http_service
import src.ray_manager as rm
from src.service import get_job_service_client
from src.service.ray_job_manager import delete_manager_actor
from tests.http_json_runner import run_http_service
from tests.resource_helpers import require_min_resources


def _require_runtime_modes_resources() -> None:
    require_min_resources(
        min_memory_gib=2.5,
        min_cpus=2,
        reason="runtime mode integration tests need enough local resources to start isolated Ray clusters reliably",
    )


def _project_ray_address(project_dir: Path) -> str | None:
    from src.util.yaml_util import load_config_to_dict

    system_config = load_config_to_dict(project_dir / ".rayexp" / "project.yaml") or {}
    system = system_config.get("system", {}) if isinstance(system_config, dict) else {}
    ray_cfg = system.get("ray", {}) if isinstance(system, dict) else {}
    address = ray_cfg.get("address")
    return str(address) if address else None


def _write_project_settings(
    project_dir: Path,
    *,
    execution_mode: str = "direct",
    service_base_url: str | None = None,
    ray_mode: str,
    ray_address: str | None = None,
    dependency_strategy: str | None = None,
) -> None:
    lines = [
        "project:",
        "  name: tiny-rayexp-demo",
        "",
        "system:",
        "  execution:",
        f"    mode: {execution_mode}",
        "    service:",
        f"      base_url: {service_base_url or ''}",
        "  ray:",
        f"    mode: {ray_mode}",
        f"    address: {ray_address or ''}",
        "    remote:",
        "      num_cpus_per_task: 0",
        "      num_gpus_per_task: 0",
    ]
    if dependency_strategy:
        lines.append(f"    dependency_strategy: {dependency_strategy}")
    lines.extend(
        [
            "  artifact_storage:",
            "    enabled: true",
            "    backend: filesystem",
            "    root_dir: ./artifacts/persisted",
            "  artifact_policy:",
            "    mode: local_only",
        ]
    )
    project_dir.joinpath(".rayexp", "project.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _wait_for_job_completion(ray_address: str | None, job_id: str, *, timeout: float = 60.0):
    deadline = time.time() + timeout
    last_snapshot = None
    while time.time() < deadline:
        if ray_address:
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import json; "
                        "from src.service import get_job_service_client; "
                        f"client = get_job_service_client(ray_address={ray_address!r}, config=None); "
                        f"snapshot = client.get_job({job_id!r}); "
                        "print(json.dumps(snapshot.to_dict(), ensure_ascii=False))"
                    ),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            from src.service.interfaces import job_snapshot_from_dict

            last_snapshot = job_snapshot_from_dict(json.loads(probe.stdout.strip()))
        else:
            client = get_job_service_client(ray_address=ray_address, config=None)
            last_snapshot = client.get_job(job_id)
        if last_snapshot.status in {"succeeded", "failed", "canceled", "stopped"}:
            return last_snapshot
        time.sleep(1.0)
    raise TimeoutError(f"job {job_id} did not finish within timeout; last={last_snapshot}")


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_remote_ray_cluster(tmp_path: Path) -> tuple[str, list[str]]:
    del tmp_path
    gcs_port = _free_port()
    dashboard_port = _free_port()
    temp_dir = Path(tempfile.mkdtemp(prefix="raycluster-"))

    start_cmd = [
        "ray",
        "start",
        "--head",
        "--node-ip-address=127.0.0.1",
        "--num-cpus=2",
        f"--port={gcs_port}",
        f"--dashboard-port={dashboard_port}",
        "--disable-usage-stats",
        f"--temp-dir={temp_dir}",
    ]
    started = subprocess.run(start_cmd, check=True, capture_output=True, text=True)
    combined_output = f"{started.stdout}\n{started.stderr}"
    match = re.search(r"Local node IP.*?:\s+([0-9.]+)", combined_output)
    host = match.group(1) if match else "127.0.0.1"
    deadline = time.time() + 30.0
    while time.time() < deadline:
        status = subprocess.run(
            ["ray", "status", f"--address={host}:{gcs_port}"],
            check=False,
            capture_output=True,
            text=True,
        )
        if status.returncode == 0:
            time.sleep(1.0)
            break
        time.sleep(0.5)
    else:
        raise TimeoutError(f"remote Ray cluster did not become ready on {host}:{gcs_port}")
    return f"{host}:{gcs_port}", ["ray", "stop", "--force"]


def test_cli_run_succeeds_with_same_experiment_in_local_mode(tiny_rayexp_project: Path):
    from src.cli.app import main

    _require_runtime_modes_resources()
    _write_project_settings(tiny_rayexp_project, ray_mode="local", ray_address=None)
    ray_address = _project_ray_address(tiny_rayexp_project)

    delete_manager_actor(ray_address=None, config=None)
    rm.close_ray()
    try:
        stdout = io.StringIO()
        exit_code = main(
            ["--project-dir", str(tiny_rayexp_project), "run", "experiments/train_tiny.yaml", "--json"],
            stdout=stdout,
        )
        payload = json.loads(stdout.getvalue())

        assert exit_code == 0
        assert payload["status"] == "submitted"
        job_id = payload["job_id"]

        final_snapshot = _wait_for_job_completion(ray_address, job_id)
        assert final_snapshot.status == "succeeded", final_snapshot.message
        assert isinstance(final_snapshot.result, dict)
        assert final_snapshot.result["marker"] == "tiny-demo-runtime-ok"
        assert final_snapshot.result["source"] == "managed_job"
        assert final_snapshot.result["environment_class"] == "TinyCounterEnv"
    finally:
        delete_manager_actor(ray_address=None, config=None)
        rm.close_ray()


def test_cli_run_succeeds_with_same_experiment_on_external_ray_cluster(
    tiny_rayexp_project: Path,
    tmp_path: Path,
):
    from src.cli.app import main

    _require_runtime_modes_resources()
    ray_address, stop_cmd = _start_remote_ray_cluster(tmp_path)
    _write_project_settings(
        tiny_rayexp_project,
        ray_mode="remote",
        ray_address=ray_address,
        dependency_strategy="cluster_preinstalled",
    )

    rm.close_ray()
    try:
        stdout = io.StringIO()
        exit_code = main(
            ["--project-dir", str(tiny_rayexp_project), "run", "experiments/train_tiny.yaml", "--json"],
            stdout=stdout,
        )
        payload = json.loads(stdout.getvalue())

        assert exit_code == 0
        assert payload["status"] == "submitted"
        job_id = payload["job_id"]

        final_snapshot = _wait_for_job_completion(ray_address, job_id)
        assert final_snapshot.status == "succeeded", final_snapshot.message
        assert isinstance(final_snapshot.result, dict)
        assert final_snapshot.result["marker"] == "tiny-demo-runtime-ok"
        assert final_snapshot.result["source"] == "managed_job"
        assert final_snapshot.result["environment_class"] == "TinyCounterEnv"
    finally:
        try:
            delete_manager_actor(ray_address=ray_address, config=None)
        except Exception:
            pass
        try:
            rm.close_ray()
        except Exception:
            pass
        subprocess.run(stop_cmd, check=False, capture_output=True, text=True)


def test_cli_run_succeeds_via_local_http_service_on_remote_ray_cluster(
    tiny_rayexp_project: Path,
    remote_ray_address: str,
):
    from src.cli.app import main

    rm.close_ray()
    with run_http_service(http_service.app) as base_url:
        _write_project_settings(
            tiny_rayexp_project,
            execution_mode="service",
            service_base_url=base_url,
            ray_mode="remote",
            ray_address=remote_ray_address,
            dependency_strategy="cluster_preinstalled",
        )

        try:
            stdout = io.StringIO()
            exit_code = main(
                ["--project-dir", str(tiny_rayexp_project), "run", "experiments/train_tiny.yaml", "--json"],
                stdout=stdout,
            )
            payload = json.loads(stdout.getvalue())

            assert exit_code == 0
            assert payload["status"] == "submitted"
            job_id = payload["job_id"]

            final_snapshot = _wait_for_job_completion(remote_ray_address, job_id)
            assert final_snapshot.status == "succeeded", final_snapshot.message
            assert isinstance(final_snapshot.result, dict)
            assert final_snapshot.result["marker"] == "tiny-demo-runtime-ok"
            assert final_snapshot.result["source"] == "managed_job"

            status_stdout = io.StringIO()
            status_exit_code = main(
                ["--project-dir", str(tiny_rayexp_project), "jobs", "status", job_id, "--json"],
                stdout=status_stdout,
            )
            status_payload = json.loads(status_stdout.getvalue())

            assert status_exit_code == 0
            assert status_payload["job_id"] == job_id
            assert status_payload["status"] == "succeeded"
        finally:
            try:
                delete_manager_actor(ray_address=remote_ray_address, config=None)
            except Exception:
                pass
            try:
                rm.close_ray()
            except Exception:
                pass
