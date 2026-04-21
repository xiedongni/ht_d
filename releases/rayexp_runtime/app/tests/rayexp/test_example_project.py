from __future__ import annotations

import io
import importlib
import json
import shutil
import socket
import sys
import time
import copy
from pathlib import Path

import numpy as np

from tests.resource_helpers import require_gcc
from tests.resource_helpers import require_min_resources
from src.application.services.runtime_service import RuntimeService
from src.util.yaml_util import load_config_to_dict
from src.util.yaml_util import save_dict_to_config


def _copy_example_project(tmp_path: Path) -> Path:
    source = Path(__file__).resolve().parents[2] / "examples" / "stable_v2_demo"
    target = tmp_path / "stable_v2_demo"
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "artifacts",
            "outputs",
            "logs",
        ),
    )
    for relative in ["artifacts", "outputs", "logs"]:
        (target / relative).mkdir(parents=True, exist_ok=True)

    # Tests should remain self-contained and must not depend on the shared
    # external Ray cluster configured in the checked-in example project.
    project_config_path = target / ".rayexp" / "project.yaml"
    project_config = load_config_to_dict(project_config_path) or {}
    system = project_config.setdefault("system", {})
    execution = system.setdefault("execution", {})
    if not isinstance(execution, dict):
        execution = {}
        system["execution"] = execution
    execution["mode"] = "direct"
    service_cfg = execution.setdefault("service", {})
    if not isinstance(service_cfg, dict):
        service_cfg = {}
        execution["service"] = service_cfg
    service_cfg["base_url"] = "http://127.0.0.1:18083"
    direct_cfg = execution.setdefault("direct", {})
    if not isinstance(direct_cfg, dict):
        direct_cfg = {}
        execution["direct"] = direct_cfg
    direct_cfg["persistent_client"] = True
    daemon_cfg = execution.setdefault("daemon", {})
    if not isinstance(daemon_cfg, dict):
        daemon_cfg = {}
        execution["daemon"] = daemon_cfg
    daemon_cfg["enabled"] = True
    daemon_cfg["auto_start"] = True
    daemon_cfg["host"] = "127.0.0.1"
    daemon_cfg["port"] = _pick_free_port()
    ray_cfg = system.setdefault("ray", {})
    if not isinstance(ray_cfg, dict):
        ray_cfg = {}
        system["ray"] = ray_cfg
    ray_cfg["mode"] = "local"
    ray_cfg["address"] = None
    job_store_cfg = system.setdefault("job_store", {})
    if not isinstance(job_store_cfg, dict):
        job_store_cfg = {}
        system["job_store"] = job_store_cfg
    job_store_cfg["enabled"] = True
    job_store_cfg["backend"] = "filesystem"
    job_store_cfg["root_dir"] = "./artifacts/job_store"
    index_cfg = job_store_cfg.setdefault("index", {})
    if not isinstance(index_cfg, dict):
        index_cfg = {}
        job_store_cfg["index"] = index_cfg
    index_cfg["root_dir"] = "./artifacts/job_store/index"
    index_cfg["shard_count"] = 256
    index_cfg["authoritative"] = True
    save_dict_to_config(project_config, project_config_path.as_posix())
    return target

def _clear_demo_ext_modules() -> None:
    for module_name in list(sys.modules):
        if module_name == "demo_ext" or module_name.startswith("demo_ext."):
            sys.modules.pop(module_name, None)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_cli_json(project_dir: Path, args: list[str]) -> tuple[int, dict]:
    from src.cli.app import main

    stdout = io.StringIO()
    exit_code = main(
        ["--project-dir", str(project_dir), *args, "--json"],
        stdout=stdout,
    )
    text = stdout.getvalue().strip()
    payload = json.loads(text) if text else {}
    return exit_code, payload


def _project_daemon_port(project_dir: Path) -> int:
    project_config = load_config_to_dict(project_dir / ".rayexp" / "project.yaml") or {}
    system = project_config.get("system", {}) if isinstance(project_config, dict) else {}
    execution = system.get("execution", {}) if isinstance(system.get("execution"), dict) else {}
    daemon_cfg = execution.get("daemon", {}) if isinstance(execution.get("daemon"), dict) else {}
    return int(daemon_cfg.get("port") or 18084)


def _start_project_service(project_dir: Path) -> dict:
    exit_code, payload = _run_cli_json(project_dir, ["service", "start", "--port", str(_project_daemon_port(project_dir))])
    assert exit_code == 0
    assert payload.get("base_url")
    return payload


def _stop_project_service(project_dir: Path) -> None:
    _run_cli_json(project_dir, ["service", "stop", "--port", str(_project_daemon_port(project_dir)), "--force"])


def _wait_for_job_terminal_result(project_dir: Path, job_id: str, timeout_seconds: int = 150) -> dict:
    deadline = time.time() + timeout_seconds
    last_payload: dict = {}
    while time.time() < deadline:
        exit_code, payload = _run_cli_json(project_dir, ["jobs", "result", job_id, "--view", "full", "--include-config"])
        if exit_code == 0:
            last_payload = payload
            if str(payload.get("status", "")).lower() in {"succeeded", "failed", "canceled", "stopped"}:
                return payload
        time.sleep(1)
    raise AssertionError(f"job {job_id} did not finish within timeout; last payload: {last_payload!r}")


def _require_example_project_e2e_resources() -> None:
    require_min_resources(
        min_memory_gib=2.5,
        min_cpus=2,
        reason="example project end-to-end tests need enough local resources to start and recycle local Ray runtimes reliably",
    )


def test_example_project_train_flow_runs_end_to_end(tmp_path: Path):
    from src.service.ray_job_manager import delete_manager_actor
    from src.cli.app import main
    import src.ray_manager as rm

    _require_example_project_e2e_resources()
    project_dir = _copy_example_project(tmp_path)

    delete_manager_actor(ray_address=None, config=None)
    rm.close_ray()
    try:
        _start_project_service(project_dir)
        render_stdout = io.StringIO()
        render_code = main(
            ["--project-dir", str(project_dir), "config", "render", "experiments/train_demo.yaml"],
            stdout=render_stdout,
        )
        render_payload = json.loads(render_stdout.getvalue())

        assert render_code == 0
        assert render_payload["submitted_config"]["environment"]["module"] == "demo_ext.demo_env"
        assert render_payload["submitted_config"]["runtime_extensions"]["workspaces"][0]["uri"] == project_dir.resolve().as_uri()

        submit_stdout = io.StringIO()
        submit_code = main(
            ["--project-dir", str(project_dir), "run", "experiments/train_demo.yaml", "--json"],
            stdout=submit_stdout,
        )
        submit_payload = json.loads(submit_stdout.getvalue())

        assert submit_code == 0
        job_id = submit_payload["job_id"]
        assert job_id

        final_payload = _wait_for_job_terminal_result(project_dir, job_id)
        result = final_payload["result"]
        submitted_config = final_payload["submitted_config"]
        effective_config = final_payload["effective_config"]

        assert final_payload["status"] == "succeeded", final_payload.get("message")
        assert isinstance(result, dict)
        assert result["train_success"] is True
        assert submitted_config["training"]["checkpoint_dir"] == "./outputs/checkpoints"
        assert submitted_config["storage"]["root_dir"] == "./artifacts/exported"
        assert effective_config["training"]["checkpoint_dir"].startswith("./artifacts/exported/")
        assert result["artifact_index"]["artifacts"]["evaluationResultsPath"] is None
        assert result["artifact_index"]["artifacts"]["modelPath"].startswith("./artifacts/exported/")

        checkpoint_path = (project_dir / result["checkpoint_path"]).resolve()
        artifact_index_path = (project_dir / result["artifact_index_path"]).resolve()
        coordinator_log_path = (
            project_dir / result["artifact_index"]["artifacts"]["coordinatorLogPath"]
        ).resolve()
        service_log_path = (
            project_dir / result["artifact_index"]["artifacts"]["serviceLogPath"]
        ).resolve()
        persisted_snapshot_path = (project_dir / "artifacts" / "job_store" / "jobs" / job_id / "snapshot.json").resolve()
        index_root = (project_dir / "artifacts" / "job_store" / "index").resolve()

        for _ in range(10):
            if (
                checkpoint_path.exists()
                and artifact_index_path.is_file()
                and coordinator_log_path.is_file()
                and service_log_path.is_file()
                and persisted_snapshot_path.is_file()
                and list(index_root.glob("*.json"))
            ):
                break
            time.sleep(0.5)

        assert checkpoint_path.exists()
        assert artifact_index_path.is_file()
        assert coordinator_log_path.is_file()
        assert service_log_path.is_file()
        assert persisted_snapshot_path.is_file()
        assert list(index_root.glob("*.json"))
    finally:
        _stop_project_service(project_dir)
        delete_manager_actor(ray_address=None, config=None)
        rm.close_ray()


def test_example_project_native_library_dependency_builds_and_loads(tmp_path: Path):
    require_gcc("example project native dependency test requires a local C toolchain")
    project_dir = _copy_example_project(tmp_path)

    _clear_demo_ext_modules()
    RuntimeService().activate_project_sources(project_dir)

    dependencies = importlib.import_module("demo_ext.dependencies")
    native_info = dependencies.native_library_summary(project_dir)
    native_add = dependencies.native_add_numbers(project_dir, 11, 31)

    assert native_info["message"] == "hello-from-demo-native-library"
    assert native_info["sum_2_3"] == 5
    assert Path(native_info["path"]).is_file()
    assert native_add["inputs"] == [11, 31]
    assert native_add["result"] == 42
    assert Path(native_add["path"]).is_file()

    demo_env_module = importlib.import_module("demo_ext.demo_env")
    env = demo_env_module.DemoCounterEnv(project_root=project_dir)
    try:
        _obs, info = env.reset()
        assert info["nativeLibraryMessage"] == "hello-from-demo-native-library"
        assert info["nativeAddInputs"] == [1, 3]
        assert info["nativeAddResult"] == 4
        assert Path(info["nativeLibraryPath"]).is_file()
        _obs, _reward, _terminated, _truncated, info = env.step(1)
        assert info["nativeAddInputs"] == [1, 8]
        assert info["nativeAddResult"] == 9
    finally:
        env.close()


def test_example_project_custom_satellite_noise_wrapper_is_rendered_and_changes_observation(tmp_path: Path):
    from src.application.services.config_service import ConfigService
    from src.engine.training_coordinator import TrainingCoordinator

    _require_example_project_e2e_resources()
    project_dir = _copy_example_project(tmp_path)
    _clear_demo_ext_modules()
    RuntimeService().activate_project_sources(project_dir)

    rendered = ConfigService().render_experiment(
        project_dir,
        project_dir / "experiments" / "train_eval_satellite_sensor_noise_smoke.yaml",
    )
    env_config = rendered["effective_config"]["environment"]

    assert env_config["wrappers"][0]["module"] == "demo_ext.env_wrappers"
    assert env_config["wrappers"][0]["name"] == "ProjectObservationNoiseWrapper"
    assert env_config["wrappers"][0]["distribution"] == "student_t"

    base_env_config = json.loads(json.dumps(env_config))
    base_env_config["wrappers"] = []

    noisy_coordinator = TrainingCoordinator({"training": {}, "environment": env_config})
    base_coordinator = TrainingCoordinator({"training": {}, "environment": base_env_config})
    noisy_env = noisy_coordinator.build_env(env_config)
    base_env = base_coordinator.build_env(base_env_config)
    try:
        noisy_obs, _ = noisy_env.reset(seed=20260410)
        base_obs, _ = base_env.reset(seed=20260410)

        assert noisy_obs.shape == base_obs.shape
        assert noisy_obs.dtype == base_obs.dtype
        assert not np.allclose(noisy_obs, base_obs)
    finally:
        noisy_coordinator.close()
        base_coordinator.close()


def test_example_project_satellite_experiment_materializes_blue_policy_from_project_module(tmp_path: Path):
    from src.application.services.config_service import ConfigService

    project_dir = _copy_example_project(tmp_path)

    rendered = ConfigService().render_experiment(
        project_dir,
        project_dir / "experiments" / "train_eval_sensor_only_sparse_lstm.yaml",
    )

    agents = rendered["submitted_config"]["environment"]["agents"]

    assert sorted(agents) == ["blue_0"]
    assert agents["blue_0"]["module"] == "src.impl.basic_policy"
    assert agents["blue_0"]["class"] == "BasicPolicy"
    assert agents["blue_0"]["policy_module"] == "demo_ext.blue_policies"
    assert agents["blue_0"]["policy_class"] == "SatelliteGreedyImpulsePolicy"
    assert agents["blue_0"]["parameters"]["action_gain"] == 1.0
    assert "blue_policy" not in rendered["submitted_config"]
    assert rendered["effective_config"]["blue_policy"]["module"] == "demo_ext.blue_policies"
    assert rendered["effective_config"]["runtime_extensions"]["workspaces"]


def test_example_project_prepare_runtime_config_accepts_project_blue_policy_module(tmp_path: Path):
    from src.application.services.execution_service import ExecutionService
    from src.entry_service import prepare_runtime_config

    project_dir = _copy_example_project(tmp_path)
    _clear_demo_ext_modules()

    rendered = ExecutionService().render_experiment(
        project_dir,
        project_dir / "experiments" / "train_eval_sensor_only_sparse_lstm_small.yaml",
    )

    assert rendered["effective_config"]["runtime_extensions"]["workspaces"]

    prepared = prepare_runtime_config(copy.deepcopy(rendered["effective_config"]))
    agents = prepared["environment"]["agents"]

    assert agents["blue_0"]["policy_module"] == "demo_ext.blue_policies"
    assert agents["blue_0"]["policy_class"] == "SatelliteGreedyImpulsePolicy"


def test_example_project_train_eval_flow_persists_evaluation_results(tmp_path: Path):
    from src.service.ray_job_manager import delete_manager_actor
    from src.cli.app import main
    import src.ray_manager as rm

    _require_example_project_e2e_resources()
    project_dir = _copy_example_project(tmp_path)

    delete_manager_actor(ray_address=None, config=None)
    rm.close_ray()
    try:
        _start_project_service(project_dir)
        submit_stdout = io.StringIO()
        submit_code = main(
            ["--project-dir", str(project_dir), "run", "experiments/train_eval_demo.yaml", "--json"],
            stdout=submit_stdout,
        )
        submit_payload = json.loads(submit_stdout.getvalue())

        assert submit_code == 0
        job_id = submit_payload["job_id"]
        assert job_id

        final_payload = _wait_for_job_terminal_result(project_dir, job_id)
        result = final_payload["result"]

        assert final_payload["status"] == "succeeded", final_payload.get("message")
        assert isinstance(result, dict)
        assert result["train_success"] is True
        assert isinstance(result.get("evaluation_results"), dict)

        eval_output_rel = result["artifact_index"]["artifacts"]["evaluationResultsPath"]
        assert isinstance(eval_output_rel, str)
        assert eval_output_rel.startswith("./artifacts/exported/")

        eval_output_path = (project_dir / eval_output_rel).resolve()
        artifact_index_path = (project_dir / result["artifact_index_path"]).resolve()
        model_path = (project_dir / result["model_path"]).resolve()

        for _ in range(10):
            if eval_output_path.is_file() and artifact_index_path.is_file() and model_path.exists():
                break
            time.sleep(0.5)

        assert eval_output_path.is_file()
        assert artifact_index_path.is_file()
        assert model_path.exists()
    finally:
        _stop_project_service(project_dir)
        delete_manager_actor(ray_address=None, config=None)
        rm.close_ray()


def test_example_project_satellite_noise_smoke_experiment_runs_end_to_end(tmp_path: Path):
    from src.service.ray_job_manager import delete_manager_actor
    from src.cli.app import main
    import src.ray_manager as rm

    _require_example_project_e2e_resources()
    project_dir = _copy_example_project(tmp_path)

    delete_manager_actor(ray_address=None, config=None)
    rm.close_ray()
    try:
        _start_project_service(project_dir)
        submit_stdout = io.StringIO()
        submit_code = main(
            ["--project-dir", str(project_dir), "run", "experiments/train_eval_satellite_sensor_noise_smoke.yaml", "--json"],
            stdout=submit_stdout,
        )
        submit_payload = json.loads(submit_stdout.getvalue())

        assert submit_code == 0
        job_id = submit_payload["job_id"]
        assert job_id

        final_payload = _wait_for_job_terminal_result(project_dir, job_id)
        result = final_payload["result"]
        submitted_config = final_payload["submitted_config"]

        assert final_payload["status"] == "succeeded", final_payload.get("message")
        assert isinstance(result, dict)
        assert submitted_config["environment"]["wrappers"][0]["module"] == "demo_ext.env_wrappers"
        assert submitted_config["environment"]["wrappers"][0]["name"] == "ProjectObservationNoiseWrapper"
        assert submitted_config["environment"]["wrappers"][0]["distribution"] == "student_t"
        assert result["train_success"] is True
        assert isinstance(result.get("evaluation_results"), dict)
    finally:
        _stop_project_service(project_dir)
        delete_manager_actor(ray_address=None, config=None)
        rm.close_ray()


def test_example_project_eval_only_satellite_gaussian_multiplicative_noise_runs_end_to_end(tmp_path: Path):
    from src.service.ray_job_manager import delete_manager_actor
    from src.cli.app import main
    import src.ray_manager as rm

    _require_example_project_e2e_resources()
    project_dir = _copy_example_project(tmp_path)

    delete_manager_actor(ray_address=None, config=None)
    rm.close_ray()
    try:
        _start_project_service(project_dir)
        train_stdout = io.StringIO()
        train_code = main(
            ["--project-dir", str(project_dir), "run", "experiments/train_eval_satellite_sensor_noise_smoke.yaml", "--json"],
            stdout=train_stdout,
        )
        train_payload = json.loads(train_stdout.getvalue())

        assert train_code == 0
        train_job_id = train_payload["job_id"]
        assert train_job_id

        train_payload = _wait_for_job_terminal_result(project_dir, train_job_id)
        train_result = train_payload["result"]

        assert train_payload["status"] == "succeeded", train_payload.get("message")
        model_path = train_result["model_path"]
        assert isinstance(model_path, str) and model_path
        resolved_model_path = (project_dir / model_path).resolve().as_posix() if model_path.startswith("./") else model_path

        eval_experiment_path = project_dir / "experiments" / "eval_satellite_sensor_only_sparse_gaussian_mul_noise_smoke.yaml"
        eval_doc = load_config_to_dict(eval_experiment_path) or {}
        experiment_cfg = eval_doc.setdefault("experiment", {})
        experiment_cfg["model_path"] = resolved_model_path
        save_dict_to_config(eval_doc, eval_experiment_path.as_posix())

        eval_stdout = io.StringIO()
        eval_code = main(
            ["--project-dir", str(project_dir), "run", "experiments/eval_satellite_sensor_only_sparse_gaussian_mul_noise_smoke.yaml", "--json"],
            stdout=eval_stdout,
        )
        eval_payload = json.loads(eval_stdout.getvalue())

        assert eval_code == 0
        eval_job_id = eval_payload["job_id"]
        assert eval_job_id

        eval_payload = _wait_for_job_terminal_result(project_dir, eval_job_id)
        eval_result = eval_payload["result"]
        submitted_config = eval_payload["submitted_config"]

        assert eval_payload["status"] == "succeeded", eval_payload.get("message")
        assert isinstance(eval_result, dict)
        wrapper_cfg = submitted_config["environment"]["wrappers"][0]
        assert wrapper_cfg["module"] == "src.envs.wrappers"
        assert wrapper_cfg["name"] == "ObservationNoiseWrapper"
        assert wrapper_cfg["distribution"] == "gaussian"
        assert wrapper_cfg["mode"] == "multiplicative"
        returned_model_path = str(eval_result["model_path"])
        returned_model_path_abs = (
            (project_dir / returned_model_path).resolve().as_posix()
            if returned_model_path.startswith("./")
            else returned_model_path
        )
        assert returned_model_path_abs == resolved_model_path
        assert isinstance(eval_result.get("episode_rewards"), list)
        assert isinstance(eval_result.get("mean_reward"), float)
        assert isinstance(eval_result.get("artifact_index"), dict)
    finally:
        _stop_project_service(project_dir)
        delete_manager_actor(ray_address=None, config=None)
        rm.close_ray()


def test_example_project_train_eval_step_trace_demo_renders_hook_and_tensorboard(tmp_path: Path):
    from src.cli.app import main

    project_dir = _copy_example_project(tmp_path)

    render_stdout = io.StringIO()
    render_code = main(
        ["--project-dir", str(project_dir), "config", "render", "experiments/train_eval_step_trace_demo.yaml"],
        stdout=render_stdout,
    )
    render_payload = json.loads(render_stdout.getvalue())

    assert render_code == 0
    assert render_payload["submitted_config"]["training"]["tensorboard_log"] is True
    assert render_payload["submitted_config"]["logging"]["tensorboard_export"]["enabled"] is True
    assert render_payload["submitted_config"]["evaluation"]["step_trace"]["enabled"] is True
    hooks = render_payload["submitted_config"]["evaluation"]["step_trace"]["hooks"]
    assert isinstance(hooks, list) and hooks
    assert hooks[0]["executor"]["module"] == "src.hooks.step_trace_hooks"
    assert hooks[0]["executor"]["name"] == "quaternion_body_axes_hook"


def test_remote_minio_eval_demo_can_disable_project_workspace_in_rendered_config(tmp_path: Path):
    from src.cli.app import main

    project_dir = _copy_example_project(tmp_path)

    render_stdout = io.StringIO()
    render_code = main(
        ["--project-dir", str(project_dir), "config", "render", "experiments/eval_http_query_remote_minio_demo.yaml"],
        stdout=render_stdout,
    )
    render_payload = json.loads(render_stdout.getvalue())

    assert render_code == 0
    assert render_payload["submitted_config"]["runtime_extensions"]["workspaces"] == []


def test_example_project_satellite_step_trace_demo_renders_real_satellite_env(tmp_path: Path):
    from src.cli.app import main

    project_dir = _copy_example_project(tmp_path)

    render_stdout = io.StringIO()
    render_code = main(
        ["--project-dir", str(project_dir), "config", "render", "experiments/train_eval_satellite_step_trace_demo.yaml"],
        stdout=render_stdout,
    )
    render_payload = json.loads(render_stdout.getvalue())

    assert render_code == 0
    env_cfg = render_payload["submitted_config"]["environment"]
    assert env_cfg["module"] == "src.envs.ob_gym_multi_satellite"
    assert env_cfg["class"] == "MultiAgentOrbitalSatelliteGraphEnv"
    assert env_cfg["simulation_ref"] == "satellite_1v1_step_trace_simulation"
    assert env_cfg["training_agent_key"] == "red_0"
    assert env_cfg["red_satellite"]["body_quaternion"] == [1.0, 0.0, 0.0, 0.0]
    assert render_payload["submitted_config"]["training"]["tensorboard_log"] is True
    hooks = render_payload["submitted_config"]["evaluation"]["step_trace"]["hooks"]
    assert hooks[0]["executor"]["module"] == "src.hooks.step_trace_hooks"


def test_example_project_all_satellite_experiments_render_with_simulation_modules(tmp_path: Path):
    from src.cli.app import main

    project_dir = _copy_example_project(tmp_path)
    experiments_dir = project_dir / "experiments"
    satellite_experiments = []
    for experiment_path in sorted(experiments_dir.glob("*.yaml")):
        experiment_doc = load_config_to_dict(experiment_path) or {}
        experiment = experiment_doc.get("experiment", {}) if isinstance(experiment_doc, dict) else {}
        environment_name = str(experiment.get("environment") or "")
        if environment_name.startswith("satellite_"):
            satellite_experiments.append(experiment_path)

    assert satellite_experiments

    for experiment_path in satellite_experiments:
        render_stdout = io.StringIO()
        render_code = main(
            ["--project-dir", str(project_dir), "config", "render", experiment_path.relative_to(project_dir).as_posix()],
            stdout=render_stdout,
        )
        render_payload = json.loads(render_stdout.getvalue())
        assert render_code == 0, experiment_path.name
        env_cfg = render_payload["submitted_config"]["environment"]
        assert env_cfg["module"] == "src.envs.ob_gym_multi_satellite", experiment_path.name
        assert "simulation_ref" in env_cfg, experiment_path.name
        assert isinstance(env_cfg.get("simulation"), dict), experiment_path.name
        assert "simulation_backend" in env_cfg["simulation"], experiment_path.name


def test_example_project_remote_minio_demo_renders_remote_ray_and_object_storage(tmp_path: Path):
    from src.cli.app import main

    project_dir = _copy_example_project(tmp_path)

    render_stdout = io.StringIO()
    render_code = main(
        ["--project-dir", str(project_dir), "config", "render", "experiments/train_eval_satellite_remote_minio.yaml"],
        stdout=render_stdout,
    )
    render_payload = json.loads(render_stdout.getvalue())

    assert render_code == 0
    submitted = render_payload["submitted_config"]
    resolved_runtime = render_payload["resolved_runtime"]

    assert submitted["task"] == "train_and_evaluate"
    assert submitted["storage"]["backend"] == "minio"
    assert submitted["storage"]["bucket"] == "ht-artifacts"
    assert submitted["storage"]["root_dir"] == "demo/stable_v2_remote"
    assert submitted["storage"]["s3"]["endpoint_url"] == "http://192.168.99.242:9000"
    assert submitted["ray"]["address"] == "ray://192.168.99.242:10001"
    assert submitted["ray"]["runtime_env"]["pip"]["packages"][-1] == "boto3==1.40.18"
    assert resolved_runtime["ray"]["mode"] == "local"
    assert resolved_runtime["ray"]["address"] is None
    assert submitted["runtime_extensions"]["workspaces"][0]["uri"] == project_dir.resolve().as_uri()


def test_example_project_train_eval_step_trace_demo_runs_end_to_end(tmp_path: Path):
    from src.service.ray_job_manager import delete_manager_actor
    from src.cli.app import main
    import src.ray_manager as rm

    _require_example_project_e2e_resources()
    project_dir = _copy_example_project(tmp_path)

    delete_manager_actor(ray_address=None, config=None)
    rm.close_ray()
    try:
        _start_project_service(project_dir)
        submit_stdout = io.StringIO()
        submit_code = main(
            ["--project-dir", str(project_dir), "run", "experiments/train_eval_step_trace_demo.yaml", "--json"],
            stdout=submit_stdout,
        )
        submit_payload = json.loads(submit_stdout.getvalue())

        assert submit_code == 0
        job_id = submit_payload["job_id"]
        assert job_id

        final_payload = _wait_for_job_terminal_result(project_dir, job_id)
        result = final_payload["result"]

        assert final_payload["status"] == "succeeded", final_payload.get("message")
        assert isinstance(result, dict)

        artifact_index = result["artifact_index"]
        tensorboard_rel = artifact_index["artifacts"]["tensorboardPath"]
        training_history_rel = artifact_index["artifacts"]["trainingHistoryPath"]
        step_trace_rel = artifact_index["artifacts"]["stepTracePath"]
        eval_output_rel = artifact_index["artifacts"]["evaluationResultsPath"]

        assert isinstance(tensorboard_rel, str) and tensorboard_rel.startswith("./artifacts/exported/")
        assert isinstance(training_history_rel, str) and training_history_rel.startswith("./artifacts/exported/")
        assert isinstance(step_trace_rel, str) and step_trace_rel.startswith("./artifacts/exported/")
        assert isinstance(eval_output_rel, str) and eval_output_rel.startswith("./artifacts/exported/")

        tensorboard_dir = (project_dir / tensorboard_rel).resolve()
        training_history_path = (project_dir / training_history_rel).resolve()
        step_trace_path = (project_dir / step_trace_rel).resolve()
        eval_output_path = (project_dir / eval_output_rel).resolve()

        for _ in range(10):
            if (
                list(tensorboard_dir.glob("events.out.tfevents.*"))
                and training_history_path.is_file()
                and step_trace_path.is_file()
                and eval_output_path.is_file()
            ):
                break
            time.sleep(0.5)

        assert list(tensorboard_dir.glob("events.out.tfevents.*"))
        assert training_history_path.is_file()
        assert step_trace_path.is_file()
        assert eval_output_path.is_file()

        lines = [json.loads(line) for line in step_trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines
        assert "hook_data" in lines[0]["info"]
        assert "attitude" in lines[0]["info"]["hook_data"]
    finally:
        _stop_project_service(project_dir)
        delete_manager_actor(ray_address=None, config=None)
        rm.close_ray()


def test_example_project_custom_ppo_demo_renders_custom_algorithm(tmp_path: Path):
    from src.cli.app import main

    project_dir = _copy_example_project(tmp_path)

    render_stdout = io.StringIO()
    render_code = main(
        ["--project-dir", str(project_dir), "config", "render", "experiments/train_eval_custom_ppo_demo.yaml"],
        stdout=render_stdout,
    )
    render_payload = json.loads(render_stdout.getvalue())

    assert render_code == 0
    assert render_payload["submitted_config"]["training"]["module"] == "demo_ext.custom_ppo"
    assert render_payload["submitted_config"]["training"]["name"] == "DemoCustomPPO"
    assert render_payload["submitted_config"]["training"]["total_timesteps"] > 0


def test_example_project_custom_ppo_demo_runs_end_to_end(tmp_path: Path):
    import pytest

    pytest.importorskip("torch")

    from src.service.ray_job_manager import delete_manager_actor
    from src.cli.app import main
    import src.ray_manager as rm

    _require_example_project_e2e_resources()
    project_dir = _copy_example_project(tmp_path)

    delete_manager_actor(ray_address=None, config=None)
    rm.close_ray()
    try:
        _start_project_service(project_dir)
        submit_stdout = io.StringIO()
        submit_code = main(
            ["--project-dir", str(project_dir), "run", "experiments/train_eval_custom_ppo_demo.yaml", "--json"],
            stdout=submit_stdout,
        )
        submit_payload = json.loads(submit_stdout.getvalue())

        assert submit_code == 0
        job_id = submit_payload["job_id"]
        assert job_id

        final_payload = _wait_for_job_terminal_result(project_dir, job_id)
        result = final_payload["result"]

        assert final_payload["status"] == "succeeded", final_payload.get("message")
        assert isinstance(result, dict)
        assert result["train_success"] is True
        assert isinstance(result.get("evaluation_results"), dict)

        metrics = result["evaluation_results"]
        assert metrics["mean_reward"] >= 1.0

        model_rel = result["artifact_index"]["artifacts"]["modelPath"]
        eval_rel = result["artifact_index"]["artifacts"]["evaluationResultsPath"]
        history_rel = result["artifact_index"]["artifacts"]["trainingHistoryPath"]

        model_path = (project_dir / model_rel).resolve()
        eval_path = (project_dir / eval_rel).resolve()
        history_path = (project_dir / history_rel).resolve()

        for _ in range(10):
            if model_path.exists() and eval_path.is_file() and history_path.is_file():
                break
            time.sleep(0.5)

        assert model_path.exists()
        assert eval_path.is_file()
        assert history_path.is_file()
    finally:
        _stop_project_service(project_dir)
        delete_manager_actor(ray_address=None, config=None)
        rm.close_ray()
