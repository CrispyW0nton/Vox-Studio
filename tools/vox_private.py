"""Where Vox Studio keeps a user's private character data.

The public repository ships only workflows and fictional examples. Real character definitions (profile specs,
fine-tune sources, lab presets, pronunciation lexicons, delivery rules) live in the private directory:

    VOX_PRIVATE_DIR, else %LOCALAPPDATA%\\VoxStudio\\private

Tools read ``<private>/<name>`` when it exists and fall back to ``tools/examples/<name>`` (fictional characters).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "tools" / "examples"


def private_dir() -> Path:
    explicit = os.environ.get("VOX_PRIVATE_DIR")
    if explicit:
        return Path(explicit)
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "VoxStudio" / "private"


def config_path(name: str) -> Path:
    """The private copy of ``name`` if the user has one, else the bundled fictional example."""
    private = private_dir() / name
    return private if private.is_file() else EXAMPLES / name


def load_json(name: str, default=None):
    path = config_path(name)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
