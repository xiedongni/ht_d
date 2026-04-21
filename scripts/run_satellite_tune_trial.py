import argparse
import copy
import json
import pathlib
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one satellite tuning trial and persist the result as JSON.")
    parser.add_argument("--config", required=True, help="Base JSON config path")
    parser.add_argument("--override", help="JSON file with deep-merge overrides")
    parser.add_argument("--override-json", help="Inline JSON object with deep-merge overrides")
    parser.add_argument("--output", required=True, help="Result JSON output path")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    if args.override:
        override = json.loads(Path(args.override).read_text())
        config = _deep_merge(config, override)
    if args.override_json:
        override = json.loads(args.override_json)
        config = _deep_merge(config, override)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        start = time.time()
        coordinator = TrainingCoordinator(config)
        coordinator.build_env(config["environment"])
        train_ok = coordinator.train()
        evaluation = coordinator.evaluate()
        history_path = Path(config.get("training", {}).get("log_dir", "./logs")) / "training_history.json"
        coordinator.close()
        payload = {
            "ok": True,
            "train_ok": bool(train_ok),
            "elapsed_s": round(time.time() - start, 3),
            "result": evaluation,
            "config": config,
            "training_history_path": history_path.as_posix() if history_path.exists() else None,
        }
    except Exception as exc:
        payload = {
            "ok": False,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "config": config,
        }

    output_path.write_text(json.dumps(payload, indent=2))
    print(output_path.as_posix(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
