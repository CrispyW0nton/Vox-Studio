"""Stage 3: per-character voice personality profiles from the delivery pass + the emotion pass.

Reads <workspace>/{inputs,features,emotion}/<char>.* and notes/<char>.json (hand-written prose: temperament,
baseline, how each emotion is voiced, rhythm, phrasing, per-label instructions, text-cue regexes).
Writes <workspace>/<char>/
  voice_personality.json     measured profile + per-emotion delivery recipes + Vox wiring (suggestions)
  emotion_delivery_map.json  character-lab render.py --delivery-map schema
                             {"deliveries":{label:{references:[{id,audio,restored_audio,text,duration,why}],
                             voxcpm_instruction,notes}}}
  VOICE_PERSONALITY.md       short human summary
and <workspace>/index.json. Approved clone recipes are only quoted, never changed; Vox profiles are read-only
(anchor tag suggestions are written into the profile JSON, not applied).
"""
from __future__ import annotations

import collections
import datetime
import json
import math
import re
import statistics
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .config import FORMAT_VERSION, SIDECAR, Character, Workspace, read_jsonl, vox_profiles_dir

sys.path.insert(0, str(SIDECAR))
from vox_delivery import DeliveryReading, delivery_distance, text_delivery_target  # noqa: E402

FEATS = ("characters_per_second", "pitch_range_semitones", "pitch_variation_semitones", "dynamic_db",
         "pause_ratio", "pitch_slope_semitones", "terminal_pitch_delta", "energy_slope_db")
E2V = ("angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown")
E2V_RECIPE = {"angry": "angry", "happy": "amused", "sad": "sad", "surprised": "surprised",
              "fearful": "fearful", "disgusted": "disgusted"}
VOX_TO_MAP = {"neutral": "natural"}  # the voice-lab neutral/identity label is called "natural"
TEXT_DELIVERIES = ("natural", "calm", "measured", "reflective", "warm", "wry", "guarded", "wounded",
                   "resolute", "urgent", "questioning", "sarcastic")
# Recipe label -> native Vox take delivery (one of the 12) by meaning; features alone mislead for animated
# speakers (a dry character's ordinary delivery can sit nearest to Vox's 'sarcastic' shape).
SEMANTIC_TAKE_DELIVERY = {
    "conversational": "natural", "storytelling": "natural", "emphatic": "natural",
    "warmth": "warm", "amused": "wry", "dry_wit": "wry",
    "troubled": "wounded", "weary": "wounded", "sad": "wounded", "regret": "wounded",
    "stern_counsel": "resolute", "disapproving": "resolute",
    "grumbling": "urgent", "angry": "urgent", "fearful": "urgent", "surprised": "questioning",
    "disgusted": "sarcastic",
    # text-cue labels (notes/<char>.json text_cue_labels)
    "disdain": "sarcastic", "lesson": "measured", "warning": "guarded", "bitter": "wounded", "approval": "warm",
    "devotion": "warm", "flustered": "guarded", "echani_teaching": "measured", "defiant": "resolute",
    "grief": "wounded", "mourning": "wounded", "perception": "reflective", "fear": "guarded", "joking": "wry",
    "confession": "wounded", "verdict": "resolute", "technical": "natural", "war_memory": "reflective",
    "loyalty": "resolute", "suspicion": "guarded", "question": "questioning",
}
NONVERBAL = ("heh", "hah", "ha", "hm", "hmm", "hmph", "hnh", "bah", "huh", "ugh", "pah", "tsk", "ahh", "argh")
INTERJECTIONS = ("heh", "hah", "ha", "hm", "hmm", "hmph", "hnh", "bah", "ah", "oh", "eh", "huh", "ugh",
                 "well", "pah", "tsk", "ahh", "mm", "ooh", "aw", "argh", "yes", "no", "now")
CONTRACTION = re.compile(r"\b\w+'(?:s|t|re|ve|ll|d|m)\b", re.I)
# Vox sidecar build_control_instruction: delivery clause per label (vox_voxcpm_server.py, unchanged text)
VOX_DELIVERY_CONTROLS = {
    "calm": "Calm, even delivery.", "measured": "Measured, deliberate delivery.",
    "neutral": "Natural, neutral delivery.", "natural": "Natural, neutral delivery.",
    "reflective": "Warm, reflective restraint; preserve the sense of memory.",
    "wry": "Dry skepticism and restrained exasperation; never playful.",
    "guarded": "Guarded suspicion with clipped restraint; do not add anger.",
    "wounded": "Contained hurt and vulnerability; avoid melodrama.",
    "warm": "Earnest, understated warmth and relief.",
    "disapproving": "Firm moral disapproval with controlled frustration.",
    "resolute": "Steady protective resolve at the performer's volume; do not shout, bark commands, add anger, "
                "or increase intensity.",
    "emphatic": "Use only the performer's emphasis.", "urgent": "Match the performer's urgency without exceeding it.",
    "questioning": "Preserve the performer's questioning cadence.",
    "sarcastic": "Dry, controlled sarcasm; no broad comedy.",
}


def q(values, ps=(10, 50, 90), nd=3):
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None
    return {f"p{p}": round(float(np.percentile(v, p)), nd) for p in ps}


def med(values, nd=3):
    v = [x for x in values if x is not None]
    return round(float(statistics.median(v)), nd) if v else None


def syllables(word: str) -> int:
    w = word.lower().strip("'")
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def words_of(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.casefold())


def vox_detail_phrases(p: dict) -> list[str]:
    """Same thresholds and phrases as vox_voxcpm_server.build_control_instruction."""
    d = []
    if p["pitch_slope_semitones"] > 3.0:
        d.append("Gradual rise through the line.")
    elif p["pitch_slope_semitones"] < -3.0:
        d.append("Settling cadence toward the ending.")
    if p["pause_ratio"] >= 0.18:
        d.append("Keep the meaningful pauses.")
    elif p["pause_ratio"] <= 0.05:
        d.append("Connected phrasing; do not invent pauses.")
    pace = p["characters_per_second"]
    d.append("Fast pace." if pace >= 20 else "Brisk pace." if pace >= 16 else "Slow pace." if pace <= 10
             else "Deliberate pace." if pace <= 13 else "Moderate pace.")
    pr = p["pitch_range_semitones"]
    d.append("Wide pitch movement." if pr >= 10 else "Moderate pitch movement." if pr >= 6
             else "Restrained pitch movement.")
    if p["dynamic_db"] >= 16:
        d.append("Strong dynamic contrast.")
    elif p["dynamic_db"] >= 10:
        d.append("Natural dynamic contrast.")
    elif p["dynamic_db"] <= 8:
        d.append("Even volume.")
    if p["energy_slope_db"] >= 3:
        d.append("Build energy toward the ending.")
    elif p["energy_slope_db"] <= -3:
        d.append("Settle the energy toward the ending.")
    if p["terminal_pitch_delta"] >= 2.5:
        d.append("Rising ending.")
    elif p["terminal_pitch_delta"] <= -2.5:
        d.append("Falling ending.")
    return d


def nearest_text_delivery(feats: dict, reading: DeliveryReading) -> tuple[str, float]:
    best = None
    for name in TEXT_DELIVERIES:
        tf, tr = text_delivery_target(name)
        dist = delivery_distance(feats, tf, reading, tr, "", "")
        if best is None or dist < best[1]:
            best = (name, round(dist, 3))
    return best


def log_odds(char_counts: collections.Counter, other_counts: collections.Counter, prior: collections.Counter,
             min_count: int, top: int) -> list[dict]:
    """Monroe et al. informative-Dirichlet log-odds z-scores (character vs the other characters)."""
    a0 = sum(prior.values())
    n1, n2 = sum(char_counts.values()), sum(other_counts.values())
    out = []
    for w, c1 in char_counts.items():
        if c1 < min_count:
            continue
        a = prior[w]
        c2 = other_counts.get(w, 0)
        l1 = math.log((c1 + a) / (n1 + a0 - c1 - a))
        l2 = math.log((c2 + a) / (n2 + a0 - c2 - a))
        var = 1.0 / (c1 + a) + 1.0 / (c2 + a)
        out.append({"term": w, "count": c1, "z": round((l1 - l2) / math.sqrt(var), 2)})
    return sorted(out, key=lambda x: -x["z"])[:top]


def load_char(ws: Workspace, char: str) -> list[dict]:
    rows = {r["id"]: r for r in read_jsonl(ws.path("inputs", f"{char}.jsonl"))}
    for f in read_jsonl(ws.path("features", f"{char}.jsonl")):
        if f["id"] in rows and "vox_features" in f:
            rows[f["id"]].update(vox_features=f["vox_features"], register=f.get("register", {}),
                                 vox_delivery=f.get("vox_delivery"))
    for e in read_jsonl(ws.path("emotion", f"{char}.jsonl")):
        if e["id"] in rows and "probs" in e:
            rows[e["id"]]["emotion"] = dict(zip(E2V, e["probs"]))
            rows[e["id"]]["emotion_top"] = e["top"]
    out = []
    for r in rows.values():
        r["words"] = words_of(r["text"])
        out.append(r)
    return out


def eligible(r: dict) -> bool:
    d = (r.get("vox_features") or {}).get("duration_seconds") or r.get("duration") or 0
    return (r.get("ref_block") is None and r.get("kind") == "speech" and r.get("channel") == "direct"
            and r.get("tts_usable", True) and r.get("split") != "test" and 2.5 <= d <= 12.0
            and (r.get("wer") is None or r["wer"] <= 0.15) and "vox_features" in r)


def robust_scale(rows: list[dict]) -> dict:
    s = {}
    for k in FEATS:
        v = [r["vox_features"][k] for r in rows if "vox_features" in r]
        iqr = float(np.percentile(v, 75) - np.percentile(v, 25)) if v else 1.0
        s[k] = max(iqr / 1.349, 1e-3)
    return s


def zdist(f: dict, center: dict, scale: dict) -> float:
    return math.sqrt(sum(((f[k] - center[k]) / scale[k]) ** 2 for k in FEATS) / len(FEATS))


def diverse(cands: list[dict], n: int) -> list[dict]:
    picked = []
    for r in cands:
        t = re.sub(r"[^a-z ]", "", r["text"].casefold())
        if any(SequenceMatcher(None, t, re.sub(r"[^a-z ]", "", p["text"].casefold())).ratio() > 0.6 for p in picked):
            continue
        picked.append(r)
        if len(picked) >= n:
            break
    return picked


def label_summary(members: list[dict], total: int) -> dict:
    f = {k: med([r["vox_features"][k] for r in members]) for k in FEATS}
    emo = collections.Counter(r.get("emotion_top") for r in members if r.get("emotion_top"))
    return {
        "clips": len(members), "share": round(len(members) / max(total, 1), 4),
        "vox_feature_medians": f,
        "intensity_median": med([r["vox_delivery"]["intensity"] for r in members]),
        "pace_median": med([r["vox_delivery"]["pace"] for r in members]),
        "expressiveness_median": med([r["vox_delivery"]["expressiveness"] for r in members]),
        "f0_hz_median": med([r["register"].get("f0_hz_median") for r in members if r.get("register")], 1),
        "emotion2vec_top_classes": {k: round(v / len(members), 3) for k, v in emo.most_common(4)},
    }


def ref_entry(r: dict, why: str, restored_dir: Path | None) -> dict:
    restored = restored_dir / f"{r['id']}.wav" if restored_dir else None
    return {
        "id": r["id"], "audio": r["audio"],
        "restored_audio": str(restored) if restored and restored.exists() else r["audio"],
        "text": r["text"], "duration": round((r.get("duration") or r["vox_features"]["duration_seconds"]), 3),
        "why": why, "vox_label": r["vox_delivery"]["label"], "intensity": r["vox_delivery"]["intensity"],
        "emotion_top": r.get("emotion_top"),
    }


def vox_profile_info(pid: str, clip_labels: dict[str, list[str]]) -> dict:
    path = vox_profiles_dir() / pid / "profile.json"
    if not path.exists():
        return {"profile_id": pid, "missing": True}
    j = json.loads(path.read_text(encoding="utf-8"))
    anchors = j.get("style_anchors", [])
    patch, matched = {}, 0
    for a in anchors:
        stem = Path(str(a.get("source", ""))).stem.casefold()
        labels = clip_labels.get(stem)
        if labels:
            matched += 1
            if set(labels) - set(a.get("delivery_tags", [])):
                patch[a["audio"]] = sorted(set(labels) | set(a.get("delivery_tags", [])))
    recipe = j.get("kja_recipe")
    return {
        "profile_id": pid, "name": j.get("name"), "review_status": j.get("review_status"),
        "delivery_profile": j.get("delivery_profile"), "style_anchors": len(anchors),
        "anchors_matched_to_corpus": matched,
        "approved_recipe_quoted": {k: recipe.get(k) for k in ("mode", "lora_step", "cfg", "inference_timesteps",
                                                                "identity_ref_id", "prompt_ids", "instruction",
                                                                "winning_line_directions", "mastering_chain",
                                                                "director_scores") if k in recipe}
        if isinstance(recipe, dict) else None,
        "suggested_anchor_delivery_tags": patch,
        "suggested_anchor_delivery_tags_note": (
            "NOT applied. Vox select_style_anchor gives an anchor whose delivery_tags contain the requested "
            "take delivery a -1.0 distance bonus (vox_profiles.anchor_direction_adjustment). Apply only in a NEW "
            "profile revision after director listening; existing identities are never overwritten."),
    }


def build(ws: Workspace, c: Character, all_rows: dict[str, list[dict]]) -> dict:
    char = c.key
    rows = [r for r in all_rows[char] if "vox_features" in r and r.get("kind") == "speech"]
    total = len(rows)
    if not total:
        raise SystemExit(f"{char}: no measured clips; run the delivery pass first")
    notes = ws.notes(char)
    scale = robust_scale(rows)
    center = {k: med([r["vox_features"][k] for r in rows]) for k in FEATS}
    elig = [r for r in rows if eligible(r)]

    # ---- distributions
    vox_counts = collections.Counter(r["vox_delivery"]["label"] for r in rows)
    with_emo = [r for r in rows if r.get("emotion")]
    emo_top = collections.Counter(r["emotion_top"] for r in with_emo)
    emo_mean = {k: round(float(np.mean([r["emotion"][k] for r in with_emo])), 4) for k in E2V} if with_emo else {}
    strong = collections.Counter(r["emotion_top"] for r in with_emo
                                 if r["emotion_top"] != "neutral" and r["emotion"][r["emotion_top"]] >= 0.5)
    inten = [r["vox_delivery"]["intensity"] for r in rows]
    cross = {}
    for lab, _ in vox_counts.most_common():
        m = [r for r in with_emo if r["vox_delivery"]["label"] == lab]
        c = collections.Counter(r["emotion_top"] for r in m)
        cross[lab] = {k: round(v / len(m), 3) for k, v in c.most_common(3)} if m else {}

    # ---- pacing + register
    sylps, wpl = [], []
    for r in rows:
        d = r["vox_features"]["duration_seconds"]
        if d > 0.5 and r["words"]:
            sylps.append(sum(syllables(w) for w in r["words"]) / d)
        wpl.append(len(r["words"]))
    reg = [r["register"] for r in rows if r.get("register")]
    acoustic = {k: q([r["vox_features"][k] for r in rows]) for k in FEATS}
    acoustic["duration_seconds"] = q([r["vox_features"]["duration_seconds"] for r in rows])
    register = {
        "f0_hz_median_of_clips": q([x["f0_hz_median"] for x in reg], nd=1),
        "f0_hz_low_p10_of_clip_p10": round(float(np.percentile([x["f0_hz_p10"] for x in reg], 10)), 1) if reg else None,
        "f0_hz_high_p90_of_clip_p90": round(float(np.percentile([x["f0_hz_p90"] for x in reg], 90)), 1) if reg else None,
        "level_dbfs": q([x["level_dbfs"] for x in reg], nd=2),
    }

    # ---- text habits
    texts = [r["text"] for r in rows]
    n = max(len(texts), 1)
    all_words = [w for r in rows for w in r["words"]]
    openers = collections.Counter()
    tic_rows = collections.defaultdict(list)
    for r in rows:
        first = re.match(r"\s*([A-Za-z']+)", r["text"])
        if first:
            w = first.group(1).casefold()
            openers[w] += 1
            if w in INTERJECTIONS and re.match(r"\s*[A-Za-z']+[.,!?-]", r["text"]):
                tic_rows[w].append(r)
    char_c = collections.Counter(all_words)
    other_c = collections.Counter(w for c, rr in all_rows.items() if c != char for r in rr for w in r["words"])
    prior = collections.Counter({w: 0.01 * (char_c[w] + other_c[w]) + 0.01 for w in set(char_c) | set(other_c)})
    bi = collections.Counter(f"{a} {b}" for r in rows for a, b in zip(r["words"], r["words"][1:]))
    obi = collections.Counter(f"{a} {b}" for c, rr in all_rows.items() if c != char for r in rr
                              for a, b in zip(r["words"], r["words"][1:]))
    bprior = collections.Counter({w: 0.01 * (bi[w] + obi[w]) + 0.01 for w in set(bi) | set(obi)})
    text_habits = {
        "lines": n, "words_per_line": q(wpl, nd=1),
        "question_share": round(sum(t.strip().endswith("?") for t in texts) / n, 3),
        "exclamation_share": round(sum("!" in t for t in texts) / n, 3),
        "ellipsis_share": round(sum(("..." in t or "\u2026" in t) for t in texts) / n, 3),
        "dash_share": round(sum(bool(re.search(r"\s-\s|--|\u2014", t)) for t in texts) / n, 3),
        "contractions_per_100_words": round(100 * sum(len(CONTRACTION.findall(t)) for t in texts) / max(len(all_words), 1), 2),
        "first_person_I_per_100_words": round(100 * char_c["i"] / max(len(all_words), 1), 2),
        "you_per_100_words": round(100 * char_c["you"] / max(len(all_words), 1), 2),
        "top_openers": dict(openers.most_common(10)),
        "interjection_openers": {w: len(v) for w, v in sorted(tic_rows.items(), key=lambda x: -len(x[1]))},
        "nonverbal_tokens_anywhere": {w: c for w, c in sorted(
            ((w, sum(w in r["words"] for r in rows)) for w in NONVERBAL), key=lambda x: -x[1]) if c},
        "distinctive_words": log_odds(char_c, other_c, prior, 4, 25),
        "distinctive_bigrams": log_odds(bi, obi, bprior, 3, 15),
    }

    # ---- recipes
    recipes: dict[str, dict] = {}
    clip_labels: dict[str, list[str]] = collections.defaultdict(list)

    def add_recipe(label: str, source: str, members: list[dict], refs: list[dict], why: str):
        if len(members) < 3 or not refs:
            return
        s = label_summary(members, total)
        reading = DeliveryReading(label=label, instruction="", pace=s["pace_median"] or 0.5,
                                  expressiveness=s["expressiveness_median"] or 0.5,
                                  intensity=s["intensity_median"] or 0.5)
        nearest, dist = nearest_text_delivery(s["vox_feature_medians"], reading)
        base = re.sub(r"_(lab|e2v)$", "", label)
        take_delivery = base if base in TEXT_DELIVERIES else SEMANTIC_TAKE_DELIVERY.get(base, nearest)
        details = vox_detail_phrases(s["vox_feature_medians"])
        clause = notes.get("label_instructions", {}).get(label) or VOX_DELIVERY_CONTROLS.get(
            label, VOX_DELIVERY_CONTROLS.get(take_delivery, "Match the performer's delivery."))
        voice = notes.get("voice_clause", "")
        recipes[label] = {
            "label": label, "source": source, **s,
            "vox_take_delivery": take_delivery,
            "vox_nearest_delivery_by_features": {"delivery": nearest, "distance": dist},
            "vox_control_details": details,
            "voxcpm_instruction": " ".join(x for x in (voice, clause, " ".join(details)) if x).strip(),
            "how_voiced": notes.get("how_emotions_voiced", {}).get(label),
            "references": [ref_entry(r, why, c.restored_dir) for r in refs],
        }
        for r in members:
            clip_labels[r["id"].casefold()].append(label)

    # Vox delivery engine labels
    for lab in vox_counts:
        members = [r for r in rows if r["vox_delivery"]["label"] == lab]
        lc = {k: med([r["vox_features"][k] for r in members]) for k in FEATS}
        li = med([r["vox_delivery"]["intensity"] for r in members])
        cands = sorted((r for r in elig if r["vox_delivery"]["label"] == lab),
                       key=lambda r: zdist(r["vox_features"], lc, scale) + abs(r["vox_delivery"]["intensity"] - li))
        add_recipe(VOX_TO_MAP.get(lab, lab), "vox_delivery_engine", members, diverse(cands, 6),
                   f"Vox detect_delivery = {lab}; closest to the label's median Vox features")
    # emotion2vec classes (descriptive)
    for cls, rlabel in E2V_RECIPE.items():
        members = [r for r in with_emo if r["emotion"][cls] >= 0.4]
        cands = sorted((r for r in elig if r.get("emotion") and r["emotion"][cls] >= 0.4),
                       key=lambda r: -r["emotion"][cls])
        if rlabel in recipes:
            rlabel = f"{rlabel}_e2v"
        add_recipe(rlabel, "emotion2vec_plus_base", members, diverse(cands, 6),
                   f"emotion2vec+ {cls} probability >= 0.4 (highest first)")
    # existing lab label pools (earlier evidence-backed maps), measured with the Vox engine
    by_id = {r["id"]: r for r in rows}
    for dm in c.lab_maps:
        rel = dm.name if dm else ""
        if not dm or not dm.exists():
            continue
        for lab, entry in json.loads(dm.read_text(encoding="utf-8"))["deliveries"].items():
            members = [by_id[x["id"]] for x in entry["references"] if x["id"] in by_id]
            refs = [r for r in members if eligible(r)]
            key = lab if lab not in recipes else f"{lab}_lab"
            add_recipe(key, f"lab_map:{rel}", members, refs, f"lab delivery map '{lab}' pool ({rel})")
    # character text-cue labels (like Vox specialize_delivery's per-character regex rules), measured by Vox
    for lab, spec in notes.get("text_cue_labels", {}).items():
        # spec: regex, or {"regex": ..., "rank": "rising_end"} (references with the most rising line ending first)
        pattern = spec if isinstance(spec, str) else spec["regex"]
        members = [r for r in rows if re.search(pattern, r["text"], re.I)]
        if len(members) < 3:
            continue
        lc = {k: med([r["vox_features"][k] for r in members]) for k in FEATS}
        if isinstance(spec, dict) and spec.get("rank") == "rising_end":
            cands = sorted((r for r in members if eligible(r) and r["vox_features"]["terminal_pitch_delta"] > 0.5),
                           key=lambda r: -r["vox_features"]["terminal_pitch_delta"])
        else:
            cands = sorted((r for r in members if eligible(r)), key=lambda r: zdist(r["vox_features"], lc, scale))
        key = lab if lab not in recipes else f"{lab}_cue"
        add_recipe(key, "text_cue:notes", members, diverse(cands, 6),
                   f"text cue /{pattern}/; closest to the cue group's median Vox features")
    # signature interjections: real non-verbal openers to splice (tts-line-spelling rule)
    tics = {}
    for w, rr in tic_rows.items():
        if len(rr) >= 3:
            short = sorted((r for r in rr if r.get("ref_block") is None and r.get("split") != "test"),
                           key=lambda r: r["vox_features"]["duration_seconds"])[:6]
            tics[w] = {"lines": len(rr), "share": round(len(rr) / n, 4),
                       "splice_candidates": [{"id": r["id"], "audio": r["audio"], "text": r["text"],
                                              "duration": r["vox_features"]["duration_seconds"]} for r in short]}

    emotion_map = {"deliveries": {
        lab: {"references": [{k: ref[k] for k in ("id", "audio", "restored_audio", "text", "duration", "why")}
                             for ref in rec["references"]],
              "voxcpm_instruction": rec["voxcpm_instruction"],
              "notes": f"{rec['source']}; {rec['clips']} clips ({rec['share']:.1%}); Vox take delivery "
                       f"'{rec['vox_take_delivery']}'; intensity median {rec['intensity_median']}"}
        for lab, rec in recipes.items()}}

    vox_wiring = [vox_profile_info(pid, clip_labels) for pid in c.vox_profiles]
    profile = {
        "format": "vox.voice_personality", "version": FORMAT_VERSION, "character": char, "display_name": c.display,
        "game": c.game, "generated": datetime.date.today().isoformat(),
        "engine": {
            "delivery": "Vox Studio sidecar vox_delivery.detect_delivery/specialize_delivery on "
                        "prepare_voxcpm_profiles.style_features, baseline = the character's own clips",
            "emotion": "emotion2vec+ base via Vox character-lab metric_emotion.analyse (CPU, offline); classes "
                       "are descriptive (trained on everyday speech)",
            "register": "librosa.yin f0 Hz on the same audio",
        },
        "source": {
            "inputs": str(ws.path("inputs", f"{char}.jsonl")),
            "clips_analysed": total, "seconds_analysed": round(sum(r["vox_features"]["duration_seconds"] for r in rows), 1),
            "reference_eligible_clips": len(elig),
            "text_sources": dict(collections.Counter(r.get("text_source") for r in rows)),
            "too_little_audio": total < 150,
        },
        "personality": {k: notes.get(k) for k in ("core_temperament", "emotional_baseline", "emotional_range",
                                                   "speech_rhythm", "favoured_phrasing", "cautions")},
        "measured": {
            "vox_delivery_labels": {k: {"clips": v, "share": round(v / total, 4)} for k, v in vox_counts.most_common()},
            "intensity": {**q(inten, (10, 25, 50, 75, 90)),
                          "low_lt_0.33": round(sum(x < 0.33 for x in inten) / total, 3),
                          "mid": round(sum(0.33 <= x < 0.6 for x in inten) / total, 3),
                          "high_ge_0.6": round(sum(x >= 0.6 for x in inten) / total, 3)},
            "pace_index": q([r["vox_delivery"]["pace"] for r in rows]),
            "expressiveness_index": q([r["vox_delivery"]["expressiveness"] for r in rows]),
            "emotion2vec_top_class_share": {k: round(v / len(with_emo), 3) for k, v in emo_top.most_common()} if with_emo else {},
            "emotion2vec_strong_non_neutral": {k: v for k, v in strong.most_common()},
            "emotion2vec_mean_probability": emo_mean,
            "delivery_x_emotion": cross,
            "acoustic_vox_features": acoustic, "register": register,
            "pacing": {"syllables_per_second": q(sylps, nd=2),
                       "characters_per_second": acoustic["characters_per_second"],
                       "pause_ratio": acoustic["pause_ratio"]},
            "text_habits": text_habits,
        },
        "delivery_recipes": recipes,
        "signature_interjections": tics,
        "usage": {
            "render_py": (f"set VOICE_LAB_CHARACTER={char} and pass "
                          f"--delivery-map {ws.path(char, 'emotion_delivery_map.json')}; give each takes-script "
                          f"line the recipe label as 'delivery'. Keep the approved recipe's mode/step/cfg/identity."),
            "vox_take": "pass the recipe's vox_take_delivery as the Vox take 'delivery' (12 native choices); Vox "
                        "then picks the closest style anchor of the profile.",
            "rule": "Profiles inform emotion selection only. Approved clone recipes (identity clip, LoRA step, "
                    "cfg, mastering chain) are unchanged; every take still needs the director's listening gate.",
        },
        "vox_wiring": vox_wiring,
        "approved_recipe_note": notes.get("approved_recipe_note"),
        "extra_md": notes.get("extra_md", []),
    }
    out = ws.path(char)
    out.mkdir(parents=True, exist_ok=True)
    (out / "voice_personality.json").write_text(json.dumps(profile, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "emotion_delivery_map.json").write_text(json.dumps(emotion_map, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "VOICE_PERSONALITY.md").write_text(markdown(profile), encoding="utf-8")
    return profile


STOP = {"the", "a", "an", "and", "as", "of", "to", "in", "on", "is", "it", "its", "i", "you", "we", "they", "he",
         "she", "has", "have", "their", "your", "my", "me", "was", "that", "this", "be", "for", "at", "by", "with"}


def pct(x):
    return f"{100 * x:.0f}%" if x is not None else "-"


def markdown(p: dict) -> str:
    m, s, per = p["measured"], p["source"], p["personality"]
    L = [f"# {p['display_name']}: voice personality ({p['version']})", "",
         f"{p['game'] or 'Original'}. {s['clips_analysed']} original clips, {s['seconds_analysed'] / 60:.1f} min of "
         f"speech with exact text, analysed with Vox Studio's delivery engine and emotion2vec+. Machine-readable: "
         f"`voice_personality.json`; render map: `emotion_delivery_map.json`.", ""]
    if s["too_little_audio"]:
        L += ["**Thin source:** fewer than 150 clips; treat label pools with few clips as tentative.", ""]
    for key, title in (("core_temperament", "Core temperament"), ("emotional_baseline", "Emotional baseline"),
                       ("emotional_range", "Emotional range"), ("speech_rhythm", "Speech rhythm"),
                       ("favoured_phrasing", "Words and phrasing"), ("cautions", "Cautions for new lines")):
        if per.get(key):
            L += [f"**{title}.** {per[key]}", ""]
    reg = m["register"]
    ac = m["acoustic_vox_features"]
    th = m["text_habits"]
    L += ["## What the engine measured", "",
          "| Measure | Value |", "|---|---|",
          f"| Pitch (median of clip medians, p10-p90) | {reg['f0_hz_median_of_clips']['p50']} Hz "
          f"({reg['f0_hz_median_of_clips']['p10']}-{reg['f0_hz_median_of_clips']['p90']}) |",
          f"| Pitch range per line (p10/p50/p90) | {ac['pitch_range_semitones']['p10']} / "
          f"{ac['pitch_range_semitones']['p50']} / {ac['pitch_range_semitones']['p90']} st |",
          f"| Dynamic range per line (p50) | {ac['dynamic_db']['p50']} dB |",
          f"| Pace (p10/p50/p90) | {ac['characters_per_second']['p10']} / {ac['characters_per_second']['p50']} / "
          f"{ac['characters_per_second']['p90']} chars/s; {m['pacing']['syllables_per_second']['p50']} syll/s |",
          f"| Pause ratio (p50) | {ac['pause_ratio']['p50']} |",
          f"| Line ending (terminal pitch delta p50) | {ac['terminal_pitch_delta']['p50']} st |",
          f"| Intensity (Vox, p10/p50/p90) | {m['intensity']['p10']} / {m['intensity']['p50']} / {m['intensity']['p90']}"
          f" (low {pct(m['intensity']['low_lt_0.33'])}, mid {pct(m['intensity']['mid'])}, high "
          f"{pct(m['intensity']['high_ge_0.6'])}) |",
          f"| Words per line (p50) | {th['words_per_line']['p50']} |",
          f"| Questions / exclamations / ellipses | {pct(th['question_share'])} / {pct(th['exclamation_share'])} / "
          f"{pct(th['ellipsis_share'])} of lines |",
          f"| Contractions | {th['contractions_per_100_words']} per 100 words |", "",
          "Vox delivery labels: " + ", ".join(f"{k} {pct(v['share'])}" for k, v in m["vox_delivery_labels"].items()) + ".",
          "",
          "emotion2vec+ top class: " + ", ".join(f"{k} {pct(v)}" for k, v in m["emotion2vec_top_class_share"].items())
          + ". Strong non-neutral (p >= 0.5): " + (", ".join(f"{k} {v}" for k, v in m["emotion2vec_strong_non_neutral"].items()) or "none") + ".",
          "",
          "Distinctive words (log-odds vs the other characters, function words hidden): "
          + ", ".join([f"{w['term']} ({w['count']})" for w in th["distinctive_words"]
                       if w["term"] not in STOP][:15]) + ".", "",
          "Distinctive phrases: " + ", ".join(f"\"{w['term']}\" ({w['count']})" for w in th["distinctive_bigrams"][:10]) + ".", ""]
    if th.get("nonverbal_tokens_anywhere"):
        L += ["Written non-verbal tokens (lines containing them): "
              + ", ".join(f"\"{k}\" {v}" for k, v in th["nonverbal_tokens_anywhere"].items())
              + ". Splice the real sound from the character's own clips instead of spelling it for TTS.", ""]
    if p["signature_interjections"]:
        L += ["Line openers with splice candidates (`signature_interjections` in the JSON): "
              + ", ".join(f"\"{k}\" {v['lines']}" for k, v in p["signature_interjections"].items()) + ".", ""]
    L += ["## Delivery recipes", "",
          "Condition on the listed original clips (ref_prompt: clip + exact transcript) or keep the approved "
          "identity clip and use the instruction (idref_instr). `Vox delivery` is the native Vox take choice.", "",
          "| Label | Source | Clips | Intensity | Vox delivery | Reference clips (first 3) |", "|---|---|---|---|---|---|"]
    for lab, r in p["delivery_recipes"].items():
        refs = ", ".join(x["id"] for x in r["references"][:3])
        src = r["source"].split(":")[0]
        L.append(f"| {lab} | {src} | {r['clips']} | {r['intensity_median']} | {r['vox_take_delivery']} | {refs} |")
    L += [""]
    hv = [(lab, r["how_voiced"]) for lab, r in p["delivery_recipes"].items() if r.get("how_voiced")]
    if hv:
        L += ["## How each emotion is voiced", ""] + [f"- **{lab}:** {t}" for lab, t in hv] + [""]
    if p.get("approved_recipe_note"):
        L += ["## Approved recipe (unchanged)", "", p["approved_recipe_note"], ""]
    L += p.get("extra_md") or []
    return "\n".join(L) + "\n"


def build_profiles(ws: Workspace, keys: list[str] | None = None) -> None:
    names = keys or list(ws.characters)
    all_rows = {k: load_char(ws, k) for k in ws.characters}
    index_path = ws.path("index.json")
    index = {"format": "vox.voice_personality_index", "version": FORMAT_VERSION, "characters": {}}
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["format"], index["version"] = "vox.voice_personality_index", FORMAT_VERSION
    for key in names:
        p = build(ws, ws.characters[key], all_rows)
        index["characters"][key] = {
            "display_name": p["display_name"], "game": p["game"],
            "profile": f"{key}/voice_personality.json", "summary": f"{key}/VOICE_PERSONALITY.md",
            "delivery_map": f"{key}/emotion_delivery_map.json",
            "clips": p["source"]["clips_analysed"], "minutes": round(p["source"]["seconds_analysed"] / 60, 1),
            "recipes": list(p["delivery_recipes"]), "too_little_audio": p["source"]["too_little_audio"],
        }
        print(f"{key}: {p['source']['clips_analysed']} clips, {len(p['delivery_recipes'])} recipes")
    index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
