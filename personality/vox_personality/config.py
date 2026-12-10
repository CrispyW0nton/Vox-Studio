"""Workspace layout and character registry for the personality engine.

A personality workspace is one folder:

    <workspace>/
      characters.json          registry: who to profile and where their original clips live
      notes/<char>.json        hand-written prose, per-label instructions and text-cue regexes
      inputs/<char>.jsonl      stage 0 clip list            (corpus.py)
      features/<char>.jsonl    stage 1 Vox delivery reading (delivery_pass.py)
      emotion/<char>.jsonl     stage 2 emotion2vec+ classes (emotion_pass.py, optional)
      <char>/                  stage 3 outputs               (profile.py)
        voice_personality.json, emotion_delivery_map.json, VOICE_PERSONALITY.md
      index.json               every built character (Vox Studio's Characters page reads this)

The default workspace is %LOCALAPPDATA%/VoxStudio/personality_profiles. VOX_PERSONALITY_DIR or --workspace
overrides it. Paths inside characters.json may be absolute or relative to the workspace.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

VOX_ROOT = Path(__file__).resolve().parents[2]
SIDECAR = VOX_ROOT / "third_party" / "voxcpm_sidecar"
TOOLS = VOX_ROOT / "tools"
LAB_EVAL = TOOLS / "character_lab" / "baodur-lab" / "eval"
FORMAT_VERSION = "v2"


def default_workspace() -> Path:
    env = os.environ.get("VOX_PERSONALITY_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "VoxStudio" / "personality_profiles"


@dataclass
class Character:
    key: str
    display: str
    game: str = ""
    corpus: Path | None = None              # lab corpus.jsonl (id, audio, text, split, wer, kind, channel ...)
    manifests: list[Path] = field(default_factory=list)  # folders holding dialogue_manifest.json
    lab_maps: list[Path] = field(default_factory=list)   # earlier delivery_map.json pools to re-measure
    exclusions: Path | None = None          # exclude_other_speakers.json (confirmed / near-dup / uncertain ids)
    restored_dir: Path | None = None        # folder of restored WAVs named <clip id>.wav, used as references
    vox_profiles: list[str] = field(default_factory=list)  # Vox voxcpm profile ids to suggest anchor tags for
    delivery_profile: str = ""              # vox_delivery.specialize_delivery profile name, if any
    drop_untagged: str | None = None        # regex: untagged two-speaker lines that belong to someone else


@dataclass
class Workspace:
    root: Path
    characters: dict[str, Character]

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def notes(self, key: str) -> dict:
        p = self.path("notes", f"{key}.json")
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _resolve(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(os.path.expandvars(value))
    return p if p.is_absolute() else root / p


def load_workspace(root: Path | str | None = None) -> Workspace:
    root = Path(root) if root else default_workspace()
    reg = root / "characters.json"
    if not reg.exists():
        raise SystemExit(f"No characters.json in {root}. Copy personality/examples/characters.example.json there.")
    data = json.loads(reg.read_text(encoding="utf-8"))
    chars = {}
    for key, c in data.get("characters", {}).items():
        chars[key] = Character(
            key=key, display=c.get("display", key), game=c.get("game", ""),
            corpus=_resolve(root, c.get("corpus")),
            manifests=[_resolve(root, m) for m in c.get("manifests", [])],
            lab_maps=[_resolve(root, m) for m in c.get("lab_maps", [])],
            exclusions=_resolve(root, c.get("exclusions")),
            restored_dir=_resolve(root, c.get("restored_dir")),
            vox_profiles=list(c.get("vox_profiles", [])),
            delivery_profile=c.get("delivery_profile", ""),
            drop_untagged=c.get("drop_untagged"),
        )
    return Workspace(root=root, characters=chars)


def vox_profiles_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "VoxStudio" / "voxcpm_profiles"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def below_normal_priority() -> None:
    """Analysis passes are CPU-only background work: never compete with a game, bake or render."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
