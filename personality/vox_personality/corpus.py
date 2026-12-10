"""Stage 0: one clip list per character from exact-text original corpora.

Writes <workspace>/inputs/<char>.jsonl rows:
  id, audio, text, duration?, split, wer?, kind, channel, text_source, lab_label?, ref_block, directions,
  delivery_tags, group (scene / module used to spread references).
ref_block names the reason a clip must never be used as a recipe reference: held-out test clip, near-duplicate
of a test line, confirmed other speaker, uncertain speaker or suspect short line. Sources are only read.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import Character, Workspace, write_jsonl


def _lab_labels(maps: list[Path]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for dmap in maps:
        if dmap and dmap.exists():
            for label, entry in json.loads(dmap.read_text(encoding="utf-8"))["deliveries"].items():
                for ref in entry.get("references", []):
                    labels.setdefault(ref["id"], label)
    return labels


def _blocks(exclusions: Path | None) -> dict[str, str]:
    block: dict[str, str] = {}
    if not exclusions or not exclusions.exists():
        return block
    x = json.loads(exclusions.read_text(encoding="utf-8"))
    for cid in x.get("confirmed_ids", []):
        block[cid] = "other_speaker_confirmed"
    for cid in x.get("near_duplicate_of_test", {}):
        block.setdefault(cid, "near_duplicate_of_test")
    for item in x.get("uncertain", []):
        block.setdefault(item["id"], "uncertain_speaker")
    for cid in x.get("suspect_short_lines", []):
        block.setdefault(cid, "suspect_short")
    return block


def corpus_rows(c: Character) -> list[dict]:
    rows = [json.loads(x) for x in c.corpus.read_text(encoding="utf-8").splitlines() if x.strip()]
    labels, block = _lab_labels(c.lab_maps), _blocks(c.exclusions)
    out = []
    for r in rows:
        reason = "heldout_test" if r.get("split") == "test" else block.get(r["id"])
        out.append({
            "id": r["id"], "audio": r["audio"], "text": r["text"], "duration": r.get("duration"),
            "split": r.get("split"), "wer": r.get("wer"), "kind": r.get("kind", "speech"),
            "channel": r.get("channel") or "direct", "text_source": r.get("text_source"),
            "tts_usable": r.get("tts_usable", True), "lab_label": labels.get(r["id"]),
            "ref_block": reason, "directions": r.get("directions", []),
            "delivery_tags": r.get("delivery_tags", []), "group": (r.get("dlg") or r.get("scene") or "").split(":")[0],
        })
    return out


def manifest_rows(c: Character) -> list[dict]:
    """Vox tools/prepare_kotor_character_corpus.py style manifests (dialogue_manifest.json)."""
    out, seen = [], set()
    for root in c.manifests:
        m = root / "dialogue_manifest.json"
        if not m.exists():
            print("  missing", m)
            continue
        for name, e in json.loads(m.read_text(encoding="utf-8"))["entries"].items():
            cid = e["voiceover"]
            if cid.casefold() in seen:
                continue
            seen.add(cid.casefold())
            out.append({
                "id": cid, "audio": str(root / name), "text": e["text"], "duration": None, "split": None,
                "wer": None, "kind": "speech", "channel": "direct", "text_source": e.get("text_source", "exact"),
                "tts_usable": True, "lab_label": None, "ref_block": None, "speaker_tag": e.get("speaker", ""),
                "directions": e.get("performance_directions", []), "delivery_tags": e.get("delivery_tags", []),
                "group": e.get("dialog", e.get("scene", "")),
            })
    return out


def build_inputs(ws: Workspace, keys: list[str] | None = None) -> None:
    for key in keys or list(ws.characters):
        c = ws.characters[key]
        rows = corpus_rows(c) if c.corpus else manifest_rows(c)
        rows = [r for r in rows if Path(r["audio"]).exists()]
        if c.drop_untagged:
            rows = [r for r in rows if not (re.match(c.drop_untagged, r["id"], re.I) and not r.get("speaker_tag"))]
        write_jsonl(ws.path("inputs", f"{key}.jsonl"), rows)
        print(f"{key}: {len(rows)} clips")
