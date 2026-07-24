"""Application bootstrap: logging, directories, banner."""

from __future__ import annotations

import logging
from pathlib import Path

from core.config import Config
from core.utils import create_directories

_LOG_CONFIGURED = False


def setup_logging(log_file: Path = Config.LOG_DIR / "app.log") -> None:
    global _LOG_CONFIGURED
    if _LOG_CONFIGURED:
        return
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    _LOG_CONFIGURED = True


def bootstrap(print_banner: bool = True) -> None:
    """Prepare runtime directories and logging."""
    create_directories()
    setup_logging()
    if print_banner:
        print("=" * 56)
        print(f"  {Config.PROJECT_NAME}  (v{Config.VERSION})")
        print("=" * 56)
