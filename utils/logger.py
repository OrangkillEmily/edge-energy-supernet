"""Standard-library logging utility writing simultaneously to stdout and UTF-8 log files."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    log_dir: str = "logs",
    log_file: str | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create or retrieve a configured logger that logs to both stdout and a UTF-8 file.

    Args:
        name: Logger name (typically ``__name__`` or a module identifier).
        log_dir: Directory where log files are stored. Created automatically if missing.
        log_file: Optional log filename (relative to ``log_dir``) or absolute path.
            Defaults to ``<sanitized_name>.log`` inside ``log_dir``.
        level: Logging level (e.g., ``logging.INFO``, ``logging.DEBUG``).

    Returns:
        Configured ``logging.Logger`` instance without duplicate handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        log_dir_path = Path(log_dir)
        log_dir_path.mkdir(parents=True, exist_ok=True)

        if log_file is None:
            safe_name = name.replace(".", "_").replace("/", "_").replace("\\", "_")
            file_path = log_dir_path / f"{safe_name}.log"
        else:
            file_path = log_dir_path / Path(log_file)
            file_path.parent.mkdir(parents=True, exist_ok=True)

        formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        file_handler = logging.FileHandler(file_path, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger
