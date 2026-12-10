"""Command line for the Vox Studio personality engine.

    python -m vox_personality inputs   [char ...]            stage 0: clip lists from the corpora
    python -m vox_personality delivery [char ...]            stage 1: Vox delivery engine (VoxCPM venv)
    python -m vox_personality emotion  [char ...]            stage 2: emotion2vec+ (character-lab eval venv)
    python -m vox_personality build    [char ...]            stage 3: profiles, delivery maps, summaries
    python -m vox_personality all      [char ...]            stages 0, 1 and 3 (emotion is optional)
    python -m vox_personality typical  char [--n 6]          the character's most typical reference clips
    python -m vox_personality suggest  char "line text"      recipe for a new line
    python -m vox_personality plan     char lines.json       sentence-level layering plan for a script
    python -m vox_personality pick     scores.json           pick one take per line from scored takes

--workspace PATH (or VOX_PERSONALITY_DIR) selects the workspace; see config.py for its layout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vox_personality", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inputs", "delivery", "emotion", "build", "all"):
        sub.add_parser(name).add_argument("chars", nargs="*")
    p = sub.add_parser("typical")
    p.add_argument("char")
    p.add_argument("--n", type=int, default=6)
    p = sub.add_parser("suggest")
    p.add_argument("char")
    p.add_argument("text")
    p = sub.add_parser("plan")
    p.add_argument("char")
    p.add_argument("lines", type=Path, help='JSON: {"lines":[{"id":..,"text":..}]}')
    p.add_argument("--whole-line", action="store_true", help="do not split into sentences")
    p = sub.add_parser("pick")
    p.add_argument("scores", type=Path, help='JSON: {"takes":[...]} (see selection.pick_takes)')
    p.add_argument("--max-wer", type=float, default=0.10)
    p.add_argument("--mos-floor", type=float, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "pick":
        from .selection import pick_takes
        takes = json.loads(a.scores.read_text(encoding="utf-8"))["takes"]
        print(json.dumps(pick_takes(takes, a.max_wer, a.mos_floor), indent=1))
        return 0

    ws = config.load_workspace(a.workspace)
    if a.cmd in ("inputs", "delivery", "emotion", "build", "all"):
        keys = a.chars or list(ws.characters)
        unknown = [k for k in keys if k not in ws.characters]
        if unknown:
            raise SystemExit(f"unknown characters: {', '.join(unknown)}")
        if a.cmd in ("inputs", "all"):
            from .corpus import build_inputs
            build_inputs(ws, keys)
        if a.cmd in ("delivery", "all"):
            from .analysis import delivery_pass
            delivery_pass(ws, keys)
        if a.cmd == "emotion":
            from .analysis import emotion_pass
            emotion_pass(ws, keys)
        if a.cmd in ("build", "all"):
            from .profile import build_profiles
            build_profiles(ws, keys)
        return 0

    profile_path = ws.path(a.char, "voice_personality.json")
    if a.cmd == "typical":
        from .profile import load_char
        from .selection import typical_references
        print(json.dumps(typical_references(load_char(ws, a.char), a.n), indent=1, ensure_ascii=False))
        return 0
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    from .selection import suggest_recipe
    if a.cmd == "suggest":
        print(json.dumps(suggest_recipe(profile, a.text, ws.notes(a.char)), indent=1, ensure_ascii=False))
        return 0
    if a.cmd == "plan":
        from .layering import plan_line
        notes = ws.notes(a.char)
        lines = json.loads(a.lines.read_text(encoding="utf-8"))["lines"]
        label = lambda s: suggest_recipe(profile, s, notes)["label"] or "natural"
        plans = [plan_line(ln["id"], ln["text"], label, split=not a.whole_line) for ln in lines]
        print(json.dumps({"character": a.char, "lines": plans}, indent=1, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
