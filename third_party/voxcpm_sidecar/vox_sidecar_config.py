"""Local configuration for the independently installed VoxCPM sidecar."""
from __future__ import annotations

import json
import os
from pathlib import Path


BUNDLE_DIR = Path(__file__).resolve().parent


def private_dir() -> Path:
    explicit = os.environ.get("VOX_PRIVATE_DIR")
    if explicit:
        return Path(explicit)
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "VoxStudio" / "private"


def read_config(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
