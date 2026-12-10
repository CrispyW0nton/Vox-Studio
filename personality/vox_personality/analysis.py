"""Stages 1 and 2: measure every original clip with Vox's own engines (CPU only, below-normal priority).

Stage 1 (delivery) runs in the VoxCPM sidecar venv:
  tools/prepare_voxcpm_profiles.py  load_mono + style_features (the features Vox stores on style anchors)
  third_party/voxcpm_sidecar/vox_delivery.py  detect_delivery against the character's OWN clips as baseline,
      then specialize_delivery (per-character rules from delivery_rules.json)
  plus the absolute register (librosa.yin f0 Hz percentiles) that Vox's features normalise away.
Stage 2 (emotion, optional) runs in the character-lab eval venv:
  tools/character_lab/lab/eval/metric_emotion.py (emotion2vec+ base, offline): 9-way probabilities and
  the 768-d embedding. The classes are descriptive; emotion2vec+ was trained on everyday speech.
Both passes are resumable: rows already present are kept.
"""
from __future__ import annotations

import json
import os
import sys

from .config import LAB_EVAL, SIDECAR, TOOLS, Workspace, below_normal_priority, read_jsonl


def register_hz(clip, sample_rate: int) -> dict:
    import librosa
    import numpy as np
    trimmed, _ = librosa.effects.trim(clip, top_db=38)
    f0 = librosa.yin(trimmed, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
                     sr=sample_rate, frame_length=2048, hop_length=480)
    rms = librosa.feature.rms(y=trimmed, frame_length=2048, hop_length=480)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-7), ref=np.max)
    n = min(len(f0), len(rms_db))
    voiced = f0[:n][(rms_db[:n] > -30.0) & np.isfinite(f0[:n]) & (f0[:n] < librosa.note_to_hz("C6") * 0.98)]
    if voiced.size < 5:
        return {}
    st = 12 * np.log2(voiced)
    voiced = voiced[np.abs(st - np.median(st)) < 10]
    if voiced.size < 5:
        return {}
    level = 20 * np.log10(max(float(np.sqrt(np.mean(trimmed ** 2))), 1e-7))
    return {"f0_hz_p10": round(float(np.percentile(voiced, 10)), 1),
            "f0_hz_median": round(float(np.median(voiced)), 1),
            "f0_hz_p90": round(float(np.percentile(voiced, 90)), 1),
            "level_dbfs": round(level, 2)}


def delivery_pass(ws: Workspace, keys: list[str]) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    sys.path[:0] = [str(TOOLS), str(SIDECAR)]
    import prepare_voxcpm_profiles as vp
    from vox_delivery import detect_delivery, specialize_delivery
    below_normal_priority()
    for key in keys:
        c = ws.characters[key]
        rows = read_jsonl(ws.path("inputs", f"{key}.jsonl"))
        out_path = ws.path("features", f"{key}.jsonl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        features = {r["id"]: r for r in read_jsonl(out_path) if "vox_features" in r}
        with out_path.open("a", encoding="utf-8") as fh:
            for i, r in enumerate(rows):
                if r["id"] in features:
                    continue
                try:
                    from pathlib import Path
                    clip = vp.load_mono(Path(r["audio"]))
                    rec = {"id": r["id"], "vox_features": vp.style_features(clip, r["text"]),
                           "register": register_hz(clip, vp.SAMPLE_RATE)}
                except Exception as exc:  # unreadable or silent clip
                    fh.write(json.dumps({"id": r["id"], "error": str(exc)}) + "\n")
                    continue
                features[r["id"]] = rec
                fh.write(json.dumps(rec) + "\n")
                if i % 100 == 0:
                    fh.flush()
                    print(f"{key}: {i}/{len(rows)}", flush=True)
        history = tuple({k: v for k, v in rec["vox_features"].items() if k != "duration_seconds"}
                        for rec in features.values())
        texts = {r["id"]: r["text"] for r in rows}
        final = []
        for cid, rec in features.items():
            f = rec["vox_features"]
            reading = detect_delivery(f, texts.get(cid, ""), history)
            reading = specialize_delivery(c.delivery_profile, reading, f, texts.get(cid, ""))
            final.append({**rec, "vox_delivery": {"label": reading.label, "pace": round(reading.pace, 4),
                                                  "expressiveness": round(reading.expressiveness, 4),
                                                  "intensity": round(reading.intensity, 4)}})
        out_path.write_text("".join(json.dumps(r) + "\n" for r in final), encoding="utf-8")
        print(f"{key}: {len(final)} clips analysed", flush=True)


def emotion_pass(ws: Workspace, keys: list[str], threads: int = 6) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(LAB_EVAL))
    import numpy as np
    import metric_emotion as me
    below_normal_priority()
    me.offline_env()
    import torch
    torch.set_num_threads(threads)
    model = me.load_model("cpu", threads)
    for key in keys:
        rows = read_jsonl(ws.path("inputs", f"{key}.jsonl"))
        out = ws.path("emotion", f"{key}.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        emb_path = ws.path("emotion", f"{key}_emb.npz")
        done = {r["id"] for r in read_jsonl(out)}
        embs = {}
        if emb_path.exists():
            with np.load(emb_path) as z:
                embs = {k: z[k] for k in z.files}
        with out.open("a", encoding="utf-8") as fh:
            for i, r in enumerate(rows):
                if r["id"] in done:
                    continue
                try:
                    res = me.analyse(model, r["audio"])
                except Exception as exc:
                    fh.write(json.dumps({"id": r["id"], "error": str(exc)}) + "\n")
                    continue
                embs[r["id"]] = np.asarray(res.pop("embedding"), dtype=np.float16)
                res["id"] = r["id"]
                fh.write(json.dumps(res) + "\n")
                if i % 50 == 0:
                    fh.flush()
                    np.savez(emb_path, **embs)
                    print(f"{key}: {i}/{len(rows)}", flush=True)
        np.savez(emb_path, **embs)
        print(f"{key}: done ({len(embs)} embeddings)", flush=True)
