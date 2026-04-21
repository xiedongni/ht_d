import pathlib
import sys
import time
from typing import Dict, List

import numpy as np
import yaml

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))

from src.engine.compute_graph2 import ProxyEnv


# Keep thresholds conservative to reduce flakiness on low-end machines.
STEP0_MAX_SECONDS = 45.0
STEP1_MAX_SECONDS = 15.0


def load_base_config() -> Dict:
    config_path = folder / "configs" / "environment" / "mul_env_satellite_rho_orbit.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["debug_schedule"] = False
    cfg["debug_step"] = False
    cfg["max_processes"] = 1
    cfg["random_seed"] = 20260112
    cfg["initial_state_mode"] = "fixed"
    return cfg


def run_case(name: str, cfg: Dict) -> Dict:
    # Deterministic action for comparability.
    action = np.array([0.1, 0.1, 0.1], dtype=np.float32)

    t0 = time.perf_counter()
    env = ProxyEnv(**cfg)
    t_create = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = env.reset()
    t_reset = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = env.step(action)
    t_step0 = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = env.step(action)
    t_step1 = time.perf_counter() - t0

    env.close()

    return {
        "case": name,
        "create_s": t_create,
        "reset_s": t_reset,
        "step0_s": t_step0,
        "step1_s": t_step1,
        "step0_ok": t_step0 <= STEP0_MAX_SECONDS,
        "step1_ok": t_step1 <= STEP1_MAX_SECONDS,
    }


def build_cases(base_cfg: Dict) -> List[Dict]:
    def clone_cfg() -> Dict:
        return yaml.safe_load(yaml.dump(base_cfg))

    cases = []

    # Baseline: no drag, should be fast.
    c = clone_cfg()
    c["orbital_config"]["drag"]["enabled"] = False
    cases.append({"name": "no_drag_baseline", "cfg": c})

    # Reasonable rho0 range boundary: lower bound.
    c = clone_cfg()
    c["orbital_config"]["drag"]["enabled"] = True
    c["orbital_config"]["drag"]["rho0"] = 1e-12
    cases.append({"name": "rho0_lower_boundary_1e-12", "cfg": c})

    # Reasonable rho0 range nominal value.
    c = clone_cfg()
    c["orbital_config"]["drag"]["enabled"] = True
    c["orbital_config"]["drag"]["rho0"] = 3e-12
    cases.append({"name": "rho0_nominal_3e-12", "cfg": c})

    # Reasonable rho0 range boundary: upper bound.
    c = clone_cfg()
    c["orbital_config"]["drag"]["enabled"] = True
    c["orbital_config"]["drag"]["rho0"] = 1e-9
    cases.append({"name": "rho0_upper_boundary_1e-9", "cfg": c})

    return cases


def main() -> None:
    base_cfg = load_base_config()
    cases = build_cases(base_cfg)

    print("Performance range test started")
    print(f"Thresholds: step0 <= {STEP0_MAX_SECONDS}s, step1 <= {STEP1_MAX_SECONDS}s")
    print(
        f"Init mode: {base_cfg.get('initial_state_mode')} "
        f"seed={base_cfg.get('random_seed')}"
    )

    results = []
    for item in cases:
        name = item["name"]
        cfg = item["cfg"]
        print(f"\\nRunning case: {name}")
        result = run_case(name, cfg)
        results.append(result)
        print(
            {
                "create_s": round(result["create_s"], 3),
                "reset_s": round(result["reset_s"], 3),
                "step0_s": round(result["step0_s"], 3),
                "step1_s": round(result["step1_s"], 3),
                "step0_ok": result["step0_ok"],
                "step1_ok": result["step1_ok"],
            }
        )

    all_ok = all(r["step0_ok"] and r["step1_ok"] for r in results)
    print("\\nSummary:")
    for r in results:
        print(
            f"- {r['case']}: step0={r['step0_s']:.3f}s, step1={r['step1_s']:.3f}s, "
            f"pass={r['step0_ok'] and r['step1_ok']}"
        )

    if not all_ok:
        raise AssertionError("Some reasonable-range performance test cases exceeded thresholds")


if __name__ == "__main__":
    main()
