from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    log_config = config.get("logging", {})
    log_level = log_config.get("level", "INFO")
    log_file = log_config.get("file", "framework.log")

    log_dir = Path(log_config.get("dir", "./logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    logger_name = str(log_config.get("name") or f"HydraRayRL.{(log_dir / log_file).as_posix()}")

    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.propagate = False

    if not logger.handlers:
        file_handler = logging.FileHandler(log_dir / log_file)
        file_handler.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
