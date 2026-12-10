"""Per-character settings shared by every voice-lab recipe (gsv, seedvc, voxcpm, eval, delivery, indextts).

Set VOICE_LAB_CHARACTER to the slug of a private config or a bundled example.
Relative data paths are resolved from the selected config's directory.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT.parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from vox_private import config_path  # noqa: E402

CONFIG_DIR = "tools/character_lab/characters"
PATH_KEYS = ("lab", "source_audio", "exact_manifest", "voice_lab_root", "gsv_root",
             "seedvc_root", "eval_extra", "pronunciations", "vox_sidecar", "dataset_root")
LOCALAPPDATA = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")


def slug() -> str:
    name = os.environ.get("VOICE_LAB_CHARACTER", "").strip()
    if not name:
        raise ValueError("Set VOICE_LAB_CHARACTER to a character slug (for example, juno).")
    return name


def load(name: str | None = None) -> dict:
    name = name or slug()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError(f"Invalid character slug: {name!r}")
    private = config_path(f"{CONFIG_DIR}/{name}.json")
    paths = (private, ROOT / f"{name}.json", ROOT / f"{name}.example.json")
    path = next((candidate for candidate in paths if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"No voice-lab config for {name!r}. Set up {CONFIG_DIR}/{name}.json "
                                "in the Vox Studio private directory or select a bundled example.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("slug", name) != name:
        raise ValueError(f"{path}: expected a config object for character {name!r}")
    data["slug"] = name
    for key in PATH_KEYS:
        if data.get(key):
            value = Path(data[key]).expanduser()
            data[key] = value if value.is_absolute() else (path.parent / value).resolve()
    return data


def env_override(config: dict, name: str) -> str | None:
    """Read a shared override, or the selected config's legacy alias for it."""
    alias = config.get("legacy_env", {}).get(name)
    return os.environ.get(name) or (os.environ.get(alias) if alias else None)


def engine_root(config: dict) -> Path:
    return Path(env_override(config, "VOICE_LAB_ROOT") or config.get("voice_lab_root") or ROOT.parent)
