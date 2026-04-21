from __future__ import annotations

REQUIRED_MODULES = [
    "ray",
    "ray.tune",
    "torch",
    "stable_baselines3",
    "tensorboard",
    "boto3",
    "fsspec",
    "gymnasium",
    "tree",
    "lz4",
    "ormsgpack",
    "numpy",
    "omegaconf",
    "yaml",
    "pandas",
    "pyarrow",
    "redis",
    "scipy",
    "astropy",
    "poliastro",
    "sgp4",
    "networkx",
]


def main() -> None:
    failed: list[str] = []
    for name in REQUIRED_MODULES:
        try:
            __import__(name)
        except Exception as exc:  # pragma: no cover - executed in docker build
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
    if failed:
        raise SystemExit("missing required modules:\n" + "\n".join(failed))
    print("cluster python validation ok")


if __name__ == "__main__":
    main()

