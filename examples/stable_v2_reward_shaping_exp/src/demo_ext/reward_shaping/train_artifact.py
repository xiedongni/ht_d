from __future__ import annotations

import argparse
import json

from demo_ext.reward_shaping.factory import build_reward_shaping_trainer, build_state_adapter


def parse_args():
    parser = argparse.ArgumentParser(description="Train reward shaping artifact from a collected dataset")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--algorithm", default="top")
    parser.add_argument("--config-json", default=None, help="inline JSON overrides for the trainer config")
    return parser.parse_args()


def main():
    args = parse_args()
    trainer_config = {"algorithm": args.algorithm}
    if args.config_json:
        trainer_config.update(json.loads(args.config_json))
    trainer = build_reward_shaping_trainer(trainer_config, state_adapter=build_state_adapter())
    result = trainer.fit(args.dataset_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
