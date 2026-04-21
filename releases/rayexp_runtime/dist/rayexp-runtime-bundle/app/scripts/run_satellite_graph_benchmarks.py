from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Dict, List


def base_satellite(with_sensor: bool = False) -> Dict[str, Any]:
    sat = {
        "spacecraft": {"name": "Sat", "dry_mass": 25.0, "center_of_mass": [0.0, 0.0, 0.0]},
        "fuel_budget_dv": 4.0,
        "A_over_m": 0.008,
        "C_R": 1.2,
        "C_D": 2.2,
        "frontal_area_m2": 0.12,
        "sunlit_area_m2": 0.12,
        "main_engines": [
            {
                "engine_type": "main",
                "thruster_type": "CHEMICAL",
                "name": "main",
                "fuel_type": "Hydrazine",
                "current_fuel": 1.5,
                "max_fuel": 1.5,
                "max_thrust": 2.0,
                "isp": 230.0,
                "position": [0.0, 0.0, 0.0],
                "direction": [1.0, 0.0, 0.0],
            }
        ],
        "attitude_engines": [
            {
                "engine_type": "attitude",
                "thruster_type": "MONOPROPELLANT",
                "name": "att0",
                "fuel_type": "Hydrazine",
                "current_fuel": 0.4,
                "max_fuel": 0.4,
                "rated_thrust": 0.2,
                "ips": 200.0,
                "min_impulse_bit": 0.001,
                "max_impulse_duration": 0.5,
                "min_impulse_duration": 0.01,
                "position": [0.0, 0.2, 0.0],
                "direction": [0.0, -1.0, 0.0],
            }
        ],
        "sensors": ["gyro"],
    }
    if with_sensor:
        sat["sensor_quaternion"] = [1.0, 0.0, 0.0, 0.0]
        sat["sensors"] = [
            "gyro",
            {
                "id": "tracking_sensor",
                "type": "tracking_sensor",
                "fov_deg": 60.0,
                "enable_sun": False,
                "enable_noise": False,
                "cam_axis_body": [1.0, 0.0, 0.0],
                "cam_position_body": [0.0, 0.0, 0.0],
            },
        ]
    return sat


def build_case(kind: str, n: int, backend: str) -> Dict[str, Any]:
    heavy = kind == "heavy"
    cfg = {
        "module": "src.envs.ob_gym_multi_satellite",
        "class": "MultiAgentOrbitalSatelliteGraphEnv",
        "_proxy_mode": "multi_agent",
        "multi_agent_env": True,
        "max_episode_steps": 64,
        "initial_state_mode": "fixed",
        "num_red": n,
        "num_blue": n,
        "dt": 30.0 if not heavy else 120.0,
        "have_sun": heavy,
        "have_fuel_constraint": heavy,
        "action_mode": "direct_dv" if not heavy else "thruster_control",
        "observation_mode": "state" if not heavy else "hybrid",
        "red_satellite": (
            base_satellite(with_sensor=heavy)
            if heavy
            else {"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]}
        ),
        "blue_satellite": (
            base_satellite(with_sensor=heavy)
            if heavy
            else {"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]}
        ),
        "orbital_config": {
            "orbit_type": "rv",
            "time": "2026-01-01 12:00:00",
            "time_unit": "s",
            "J2": {"enabled": heavy},
            "J3": {"enabled": False},
            "drag": {"enabled": heavy, "C_D": 2.2, "A_over_m": 0.01, "rho0": 1e-10},
            "radiation": {
                "enabled": heavy,
                "C_R": 1.5,
                "A_over_m": 0.01,
                "Wdivc_s": 4.56e-6,
                "star_position_function": "sun_position",
            },
            "thrust": {"enabled": False, "ax": 0.0, "ay": 0.0, "az": 0.0},
            "third_body": [],
        },
    }
    if backend == "sequential":
        cfg["propagation_backend"] = "sequential"
        cfg["propagation_workers"] = 1
    else:
        cfg["propagation_backend"] = backend
        cfg["propagation_workers"] = min(max(1, 2 * n), 8)
    return cfg


def _stats(samples: List[float]) -> Dict[str, float | None]:
    if not samples:
        return {"mean_ms": None, "median_ms": None, "std_ms": None, "min_ms": None, "max_ms": None}
    return {
        "mean_ms": round(mean(samples), 3),
        "median_ms": round(median(samples), 3),
        "std_ms": round(pstdev(samples), 3) if len(samples) > 1 else 0.0,
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
    }


def _run_child(case_path: Path, result_path: Path, step_count: int) -> None:
    code = f"""
import copy, json, time
import numpy as np
import ray
from src.engine.compute_graph import ProxyEnv

case_path = {str(case_path)!r}
result_path = {str(result_path)!r}
step_count = {int(step_count)!r}

with open(case_path, 'r', encoding='utf-8') as f:
    cfg = json.load(f)

if ray.is_initialized():
    ray.shutdown()
ray.init(address='local', num_cpus=8, include_dashboard=False, ignore_reinit_error=True, log_to_driver=False)

env = ProxyEnv(**copy.deepcopy(cfg))
node = env.compute_graph.nodes['_propagate_one']
obs, _ = env.reset(seed=7, auto_reset=False)
action = {{k: np.zeros(3, dtype=np.float32) for k in obs.keys()}}

step_ms = []
for _ in range(step_count):
    t = time.perf_counter()
    obs, reward, terminated, truncated, info = env.step(action)
    step_ms.append((time.perf_counter() - t) * 1000.0)

env.close()
ray.shutdown()

with open(result_path, 'w', encoding='utf-8') as f:
    json.dump({{
        'propagation_workers': int(cfg['propagation_workers']),
        'parallel_degree': int(node.parallel_degree),
        'ray_remote_args': dict(node.ray_remote_args),
        'step_ms': step_ms,
    }}, f, ensure_ascii=False)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def run_repeated_benchmark(
    *,
    scenarios: List[str],
    agent_scales: List[int],
    backends: List[str],
    repeats: int,
    step_count: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="sat_bench_") as td:
        temp_dir = Path(td)
        for scenario in scenarios:
            for agent_scale in agent_scales:
                for backend in backends:
                    case_cfg = build_case(scenario, agent_scale, backend)
                    case_path = temp_dir / f"case_{scenario}_{agent_scale}_{backend}.json"
                    case_path.write_text(json.dumps(case_cfg, ensure_ascii=False), encoding="utf-8")

                    short_step0_samples: List[float] = []
                    short_later_samples: List[float] = []
                    steady_warmup_samples: List[float] = []
                    steady_samples: List[float] = []
                    per_run_steps: List[List[float]] = []
                    propagation_workers = case_cfg["propagation_workers"]
                    parallel_degree = propagation_workers
                    ray_remote_args: Dict[str, Any] = {}

                    for repeat in range(repeats):
                        result_path = temp_dir / f"result_{scenario}_{agent_scale}_{backend}_{repeat}.json"
                        _run_child(case_path, result_path, step_count)
                        result = json.loads(result_path.read_text(encoding="utf-8"))
                        step_ms = [float(v) for v in result["step_ms"]]
                        per_run_steps.append(step_ms)
                        propagation_workers = int(result["propagation_workers"])
                        parallel_degree = int(result["parallel_degree"])
                        ray_remote_args = dict(result["ray_remote_args"])

                        if step_ms:
                            short_step0_samples.append(step_ms[0])
                            if len(step_ms) > 1:
                                short_later_samples.append(mean(step_ms[1:4]) if len(step_ms) >= 4 else mean(step_ms[1:]))

                            warmup = step_ms[:4]
                            steady = step_ms[4:]
                            if warmup:
                                steady_warmup_samples.append(mean(warmup))
                            if steady:
                                steady_samples.append(mean(steady))

                    row = {
                        "scenario": scenario,
                        "agents": f"{agent_scale}v{agent_scale}",
                        "backend": backend,
                        "propagation_workers": propagation_workers,
                        "parallel_degree": parallel_degree,
                        "ray_remote_args": ray_remote_args,
                        "repeats": repeats,
                        "steps_per_repeat": step_count,
                        "short_step0": _stats(short_step0_samples),
                        "short_later_avg": _stats(short_later_samples),
                        "steady_warmup_avg": _stats(steady_warmup_samples),
                        "steady_avg": _stats(steady_samples),
                        "per_run_steps_ms": per_run_steps,
                    }
                    rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repeated satellite compute-graph benchmarks with isolated Ray runs.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of repeats per case.")
    parser.add_argument("--steps", type=int, default=20, help="Number of steps recorded per repeat.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["light", "heavy"],
        choices=["light", "heavy"],
        help="Scenario set to benchmark.",
    )
    parser.add_argument(
        "--agent-scales",
        nargs="+",
        type=int,
        default=[1, 2, 4],
        help="Per-team agent counts, e.g. 1 2 4 for 1v1/2v2/4v4.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["sequential", "ray_tasks", "ray_actors"],
        choices=["sequential", "ray_tasks", "ray_actors"],
        help="Propagation backends to benchmark.",
    )
    parser.add_argument(
        "--output",
        default="docs/benchmarks/satellite_graph_benchmark_repeated_20260325.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    rows = run_repeated_benchmark(
        scenarios=args.scenarios,
        agent_scales=args.agent_scales,
        backends=args.backends,
        repeats=args.repeats,
        step_count=args.steps,
    )
    elapsed_s = time.perf_counter() - started

    payload = {
        "meta": {
            "repeats": args.repeats,
            "steps_per_repeat": args.steps,
            "scenarios": args.scenarios,
            "agent_scales": args.agent_scales,
            "backends": args.backends,
            "elapsed_s": round(elapsed_s, 3),
            "notes": [
                "Each repeat runs in a fresh Python subprocess and a fresh local Ray instance.",
                "short_step0 uses the first step of each repeat.",
                "short_later_avg averages steps 1..3 of each repeat when available.",
                "steady_warmup_avg averages steps 0..3 of each repeat.",
                "steady_avg averages steps 4..end of each repeat.",
            ],
        },
        "rows": rows,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote repeated benchmark to: {output_path}")


if __name__ == "__main__":
    main()
