from pathlib import Path
from core.config import Config


def create_directories():
    """
    Create all required project directories.
    Safe to call multiple times.
    """

    for directory in Config.DIRECTORIES:
        Path(directory).mkdir(parents=True, exist_ok=True)