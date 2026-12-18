"""Choose a study directory inside the configured data root."""
import os
import re

from app.config import settings


def series_path():
    name = os.getenv("PROMPTLAB_SERIES", "local")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Invalid PROMPTLAB_SERIES directory name")
    return settings.promptlab_data_dir / "studies" / name
