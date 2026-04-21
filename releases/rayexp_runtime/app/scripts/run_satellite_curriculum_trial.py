import argparse
import copy
import json
import pathlib
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.training_coordinator import TrainingCoordinator


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description="Run staged curriculum training for the satellite environment.")
    parser.add_argument("--config", required=True, help="Base JSON config path")
    parser.add_argument("--curriculum", required=True, help="Curriculum JSON path")
    parser.add_argument("--output", required=True, help="Result JSON output path")
    args = parser.parse_args()

    base_config = _load_json(args.config)
    curriculum = _load_json(args.curriculum)
    stages: List[Dict[str, Any]] = list(curriculum.get("stages", []))
    if not stages:
        raise ValueError("curriculum config must contain non-empty stages")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_path = None
    stage_results = []
    started_at = time.time()

    try:
        for stage_index, stage in enumerate(stages, start=1):
            stage_name = str(stage.get("name", f"stage_{stage_index}"))
            stage_override = dict(stage.get("config_override", {}))
            config = _deep_merge(base_config, stage_override)

            checkpoint_dir = Path(config.get("training", {}).get("checkpoint_dir", "./checkpoints"))
            checkpoint_dir = checkpoint_dir / stage_name
            config.setdefault("training", {})["checkpoint_dir"] = checkpoint_dir.as_posix()

            coordinator = TrainingCoordinator(config)
            coordinator.build_env(config["environment"])
            if model_path:
                coordinator.load_model(model_path)
            train_ok = coordinator.train()
            stage_model_path = (checkpoint_dir / "model.zip").as_posix()
            coordinator.save_model(stage_model_path)
            coordinator.close()

            stage_results.append(
                {
                    "stage": stage_name,
                    "train_ok": bool(train_ok),
                    "checkpoint_path": stage_model_path,
                    "config": config,
                }
            )
            model_path = stage_model_path

        final_eval_override = dict(curriculum.get("final_evaluation_override", {}))
        final_config = _deep_merge(base_config, final_eval_override)
        final_coordinator = TrainingCoordinator(final_config)
        final_coordinator.build_env(final_config["environment"])
        if not model_path:
            raise RuntimeError("curriculum completed without producing model_path")
        final_coordinator.load_model(model_path)
        evaluation = final_coordinator.evaluate()
        final_coordinator.close()

        payload = {
            "ok": True,
            "elapsed_s": round(time.time() - started_at, 3),
            "model_path": model_path,
            "stages": stage_results,
            "result": evaluation,
        }
    except Exception as exc:
        payload = {
            "ok": False,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "stages": stage_results,
        }

    output_path.write_text(json.dumps(payload, indent=2))
    print(output_path.as_posix(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
