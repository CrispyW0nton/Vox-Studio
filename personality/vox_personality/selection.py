"""Choosing what to condition on and which take to keep.

typical_references: the clips that sound like the character "on average throughout the game". Scene or emotion
    performances make new lines sound like performances of one emotion; new companion lines are judged against
    the everyday voice. Picks the clips closest to the character's own medians (robust z over pace, pitch level,
    pitch range and movement, pauses and dynamics), one per scene/module, clean and without laugh openers.
suggest_recipe: the recipe label for a new line (text cues from notes, questions, otherwise the typical voice).
pick_takes: chooses one take per line from scored takes:
    1. word check first (WER gate; whisper spellings listed as aliases are not errors);
    2. naturalness floor: MOS >= the originals' p05, or within 0.15 of the best take of that line;
    3. drift: reject takes whose level drops AND timbre darkens (centroid ratio) - a level drop alone is a
       natural fade;
    4. among the rest, closest to the character's average delivery over all z-scores, with pace asymmetric
       (faster than the character is penalised harder: "rushed") and flat pitch penalised;
    5. questions prefer the take with the most rising ending.
"""
from __future__ import annotations

import collections
import re
import statistics

LAUGH_OPENERS = ("heh", "ha", "hah", "huh")
TYPICAL_FEATS = ("characters_per_second", "pitch_range_semitones", "pitch_variation_semitones", "pause_ratio",
                 "dynamic_db")


def typical_references(rows: list[dict], n: int = 6, min_s: float = 2.8, max_s: float = 9.0,
                       feats: tuple[str, ...] = TYPICAL_FEATS, per_group: int = 1) -> list[dict]:
    """rows: profile inputs merged with features (id, audio, text, group, ref_block, wer, vox_features, register)."""
    speech = [r for r in rows if r.get("kind", "speech") == "speech" and r.get("tts_usable", True)
              and isinstance(r.get("vox_features"), dict) and all(k in r["vox_features"] for k in feats)]
    if not speech:
        return []
    def val(r, k):
        return r["vox_features"][k]
    use_f0 = sum(1 for r in speech if (r.get("register") or {}).get("f0_hz_median")) > len(speech) // 2
    med = {k: statistics.median(val(r, k) for r in speech) for k in feats}
    mad = {k: statistics.median(abs(val(r, k) - med[k]) for r in speech) * 1.4826 or 1.0 for k in feats}
    if use_f0:
        f0s = [r["register"]["f0_hz_median"] for r in speech if (r.get("register") or {}).get("f0_hz_median")]
        f0_med = statistics.median(f0s)
        f0_mad = statistics.median(abs(x - f0_med) for x in f0s) * 1.4826 or 1.0

    def distance(r):
        d = sum(((val(r, k) - med[k]) / mad[k]) ** 2 for k in feats)
        f0 = (r.get("register") or {}).get("f0_hz_median")
        if use_f0 and f0:
            d += ((f0 - f0_med) / f0_mad) ** 2
        return d ** 0.5

    cands = []
    for r in speech:
        dur = r["vox_features"].get("duration_seconds") or r.get("duration") or 0
        text = (r.get("text") or "").strip().lower().lstrip("[(.*")
        if r.get("ref_block") or r.get("split") == "test" or (r.get("wer") or 0) > 0.10 or not min_s <= dur <= max_s:
            continue
        if r.get("directions") or text.startswith(LAUGH_OPENERS) or "!" in (r.get("text") or ""):
            continue
        cands.append((distance(r), r))
    cands.sort(key=lambda x: x[0])
    chosen, per = [], collections.Counter()
    for d, r in cands:
        g = r.get("group") or "?"
        if per[g] >= per_group:
            continue
        per[g] += 1
        chosen.append({"id": r["id"], "audio": r["audio"], "text": r["text"],
                       "duration": round(r["vox_features"].get("duration_seconds") or r.get("duration") or 0, 3),
                       "why": f"typical delivery: distance {d:.2f} from the character's medians ({g})"})
        if len(chosen) == n:
            break
    return chosen


def suggest_recipe(profile: dict, text: str, notes: dict | None = None) -> dict:
    """Pick a delivery recipe for a new line from a built voice_personality profile."""
    recipes = profile.get("delivery_recipes", {})
    cues = (notes or {}).get("text_cue_labels", {})
    label, why = None, ""
    for lab, spec in cues.items():
        pattern = spec if isinstance(spec, str) else spec.get("regex", "")
        if pattern and re.search(pattern, text, re.I) and lab in recipes:
            label, why = lab, f"text cue /{pattern}/"
            break
    if label is None and text.rstrip(' "”').endswith("?") and "question" in recipes:
        label, why = "question", "line ends with a question"
    if label is None:
        for lab in ("typical", "natural", "conversational"):
            if lab in recipes:
                label, why = lab, "the character's everyday voice"
                break
    if label is None and recipes:
        label = max(recipes, key=lambda k: recipes[k].get("clips", 0))
        why = "the most common delivery in the corpus"
    rec = recipes.get(label, {})
    return {"label": label, "why": why, "vox_take_delivery": rec.get("vox_take_delivery", "natural"),
            "voxcpm_instruction": rec.get("voxcpm_instruction", ""), "references": rec.get("references", [])[:3]}


def _z(t: dict, k: str) -> float:
    v = (t.get("z") or {}).get(k)
    return float(v) if isinstance(v, (int, float)) else 0.0


def delivery_cost(t: dict) -> float:
    """Distance from the character's average delivery; rushed and flat takes cost more."""
    z = t.get("z") or {}
    if not z:
        return 9.0
    rest = sum(abs(v) for k, v in z.items() if isinstance(v, (int, float)) and k not in ("articulation", "pause_ratio"))
    pace = 2.0 * max(0.0, _z(t, "articulation")) + 0.5 * max(0.0, -_z(t, "articulation"))
    return rest + pace + 0.5 * abs(_z(t, "pause_ratio")) + max(0.0, -_z(t, "f0_range_st"))


def pick_takes(takes: list[dict], max_wer: float = 0.10, mos_floor: float | None = None,
               mos_margin: float = 0.15, drift_db: float = -4.0, drift_centroid: float = 0.85) -> dict:
    """takes: [{take_id, line_id, text, wer, mos?, z{...}, features{final_rel_st?}, drift{level_db, centroid_ratio}?}]
    Returns {line_id: {"pick": take_id | None, "ranked": [...], "rejected": {take_id: reason}}}."""
    by_line = collections.defaultdict(list)
    for t in takes:
        by_line[t["line_id"]].append(t)
    out = {}
    for line, ts in by_line.items():
        rejected, ok = {}, []
        best_mos = max((t["mos"] for t in ts if isinstance(t.get("mos"), (int, float))), default=None)
        for t in ts:
            if (t.get("wer") if t.get("wer") is not None else 1.0) > max_wer:
                rejected[t["take_id"]] = f"word check: WER {t.get('wer')}"
                continue
            mos = t.get("mos")
            if isinstance(mos, (int, float)) and mos_floor is not None and mos < mos_floor and \
                    (best_mos is None or mos < best_mos - mos_margin):
                rejected[t["take_id"]] = f"naturalness: MOS {mos:.2f} below {mos_floor:.2f}"
                continue
            d = t.get("drift") or {}
            if (d.get("level_db") or 0) <= drift_db and (d.get("centroid_ratio") or 1) <= drift_centroid:
                rejected[t["take_id"]] = "drift: level drop with darker timbre"
                continue
            ok.append(t)
        question = any(t.get("text", "").rstrip(' "”').endswith("?") for t in ts)
        rise = lambda t: (t.get("features") or {}).get("final_rel_st")
        if question and any(isinstance(rise(t), (int, float)) for t in ok):
            ranked = sorted(ok, key=lambda t: (-(rise(t) if isinstance(rise(t), (int, float)) else -9.0),
                                               delivery_cost(t)))
        else:
            ranked = sorted(ok, key=delivery_cost)
        out[line] = {"pick": ranked[0]["take_id"] if ranked else None,
                     "ranked": [t["take_id"] for t in ranked], "rejected": rejected}
    return out
