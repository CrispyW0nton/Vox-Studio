"""Stage Vox Studio's redistributable pretrained models for a GitHub release and write models/manifest.json.

Only models whose licences allow redistribution are packaged (Apache-2.0 or MIT). GitHub release assets must be
under 2 GiB, so larger files are split into numbered parts; tools/fetch_models.ps1 downloads, joins and verifies
them and rebuilds the Hugging Face cache layout each engine expects.

Character voices trained on other people's recordings (RVC models, LoRA adapters) are never packaged.

    python tools/package_models.py --stage D:/VoxStudioRelease/models-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

PART = 1_900 * 1024 * 1024  # bytes per release part (< 2 GiB)
LOCAL = Path(os.environ.get("LOCALAPPDATA", ""))
HOME = Path.home()
HF = HOME / ".cache" / "huggingface" / "hub"
# Where the engines keep their model caches; set VOX_ENGINE_ROOT when they live on another drive.
E = Path(os.environ.get("VOX_ENGINE_ROOT") or LOCAL / "VoxStudio" / "engines")
RVC = LOCAL / "VoxStudio" / "training" / "RVC-WebUI" / "assets"

MODELS = [
    {"id": "voxcpm2", "name": "VoxCPM2", "use": "Main text-to-speech and voice cloning engine (VoxCPM sidecar)",
     "repo": "openbmb/VoxCPM2", "revision": "7936080b41163874f38610f46f438e2c0757f9fd", "license": "Apache-2.0",
     "source": E / "voxcpm2/cache/models--openbmb--VoxCPM2/snapshots/7936080b41163874f38610f46f438e2c0757f9fd",
     "install": "%LOCALAPPDATA%/VoxStudio/engines/voxcpm2/cache", "layout": "hf"},
    {"id": "faster-whisper-base-en", "name": "faster-whisper base.en", "use": "Phrase transcription for live takes",
     "repo": "Systran/faster-whisper-base.en", "revision": "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
     "license": "MIT",
     "source": E / "voxcpm2/cache/faster-whisper/models--Systran--faster-whisper-base.en/snapshots/3d3d5dee26484f91867d81cb899cfcf72b96be6c",
     "install": "%LOCALAPPDATA%/VoxStudio/engines/voxcpm2/cache/faster-whisper", "layout": "hf"},
    {"id": "faster-whisper-large-v3-turbo", "name": "faster-whisper large-v3-turbo",
     "use": "Accurate transcription of references and word checks of takes",
     "repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "revision": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
     "license": "MIT",
     "source": E / "voxcpm2/cache/faster-whisper/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
     "install": "%LOCALAPPDATA%/VoxStudio/engines/voxcpm2/cache/faster-whisper", "layout": "hf"},
    {"id": "chatterbox", "name": "Chatterbox", "use": "Expressive TTS engine in Voice Lab (emotion exaggeration control)",
     "repo": "ResembleAI/chatterbox", "revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18", "license": "MIT",
     "source": HF / "models--ResembleAI--chatterbox/snapshots/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
     "install": "%USERPROFILE%/.cache/huggingface/hub", "layout": "hf"},
    {"id": "dia-1.6b-0626", "name": "Dia 1.6B", "use": "Vocal actions: laughs, sighs and other non-verbal sounds",
     "repo": "nari-labs/Dia-1.6B-0626", "revision": "ef2795fcc29c5abe6ffc91fd33808588b49bbc66", "license": "Apache-2.0",
     "source": HF / "models--nari-labs--Dia-1.6B-0626/snapshots/ef2795fcc29c5abe6ffc91fd33808588b49bbc66",
     "install": "%USERPROFILE%/.cache/huggingface/hub", "layout": "hf"},
    {"id": "qwen3-tts-1.7b-base", "name": "Qwen3-TTS 12Hz 1.7B Base", "use": "Audition engine in Voice Lab",
     "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
     "license": "Apache-2.0",
     "source": E / "qwen3-tts-audition/cache/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/fd4b254389122332181a7c3db7f27e918eec64e3",
     "install": "%LOCALAPPDATA%/VoxStudio/engines/qwen3-tts-audition/cache", "layout": "hf"},
    {"id": "rvc-base", "name": "RVC base models (HuBERT, RMVPE, pretrained v2)",
     "use": "Content encoder and pitch extractor for live voice conversion; pretrained weights for training RVC voices",
     "repo": "lj1995/VoiceConversionWebUI", "revision": "", "license": "MIT",
     "source": RVC, "include": ["hubert_base/*", "rmvpe/rmvpe.pt", "pretrained_v2/f0G40k.pth", "pretrained_v2/f0D40k.pth",
                                "pretrained_v2/f0G48k.pth", "pretrained_v2/f0D48k.pth"],
     "install": "%LOCALAPPDATA%/VoxStudio/training/RVC-WebUI/assets", "layout": "flat"},
]

NOT_PACKAGED = [
    {"name": "IndexTTS-2.5", "repo": "IndexTeam/IndexTTS-2.5", "license": "bilibili Model Use License (no redistribution)",
     "use": "Optional narration audition engine"},
    {"name": "emotion2vec+ base", "repo": "emotion2vec/emotion2vec_plus_base",
     "license": "FunASR Model License v1.1", "use": "Personality engine emotion pass (optional)"},
    {"name": "UTMOSv2", "repo": "sarulab-speech/UTMOSv2", "license": "MIT (downloaded by the utmosv2 package)",
     "use": "Naturalness score in the take picker"},
    {"name": "WavLM base plus SV", "repo": "microsoft/wavlm-base-plus-sv", "license": "no licence on the model card",
     "use": "Speaker-similarity check"},
    {"name": "Seed-VC real-time", "repo": "Plachta/Seed-VC", "license": "GPL-3.0 (installed by setup_performance_mirror.ps1)",
     "use": "Performance Mirror live conversion"},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def files_of(m: dict) -> list[tuple[Path, str]]:
    src: Path = m["source"]
    if "include" in m:
        out = []
        for pattern in m["include"]:
            out += [(p, p.relative_to(src).as_posix()) for p in sorted(src.glob(pattern)) if p.is_file()]
        return out
    return [(p, p.relative_to(src).as_posix()) for p in sorted(src.rglob("*"))
            if p.is_file() and ".cache" not in p.relative_to(src).parts and not p.name.endswith(".lock")]


def stage(m: dict, out: Path) -> dict:
    entry = {k: m[k] for k in ("id", "name", "use", "repo", "revision", "license", "install", "layout")}
    entry["files"] = []
    for path, rel in files_of(m):
        size = path.stat().st_size
        base = f"{m['id']}--{rel.replace('/', '--')}"
        rec = {"path": rel, "bytes": size, "sha256": sha256(path), "assets": []}
        if size < PART:
            dst = out / base
            if not dst.exists() or dst.stat().st_size != size:
                shutil.copyfile(path, dst)
            rec["assets"].append({"name": base, "bytes": size, "sha256": rec["sha256"]})
        else:
            with path.open("rb") as f:
                i = 0
                while True:
                    chunk = f.read(PART)
                    if not chunk:
                        break
                    i += 1
                    name = f"{base}.part{i:02d}"
                    (out / name).write_bytes(chunk)
                    rec["assets"].append({"name": name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
        entry["files"].append(rec)
        print(f"{m['id']}: {rel} ({size / 2**20:.0f} MB, {len(rec['assets'])} asset(s))", flush=True)
    entry["bytes"] = sum(f["bytes"] for f in entry["files"])
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--release", default="models-v1")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    a.stage.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    manifest_path = repo / "models" / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    done = {m["id"]: m for m in old.get("models", [])}
    for m in MODELS:
        if a.only and m["id"] not in a.only:
            continue
        done[m["id"]] = stage(m, a.stage)
    manifest = {
        "format": "vox.model_release", "version": 1, "release": a.release,
        "download": f"https://github.com/CrispyW0nton/Vox-Studio/releases/download/{a.release}/",
        "note": "Pretrained third-party models redistributed under their own licences (see models/licenses). "
                "Install with tools/fetch_models.ps1.",
        "models": [done[m["id"]] for m in MODELS if m["id"] in done],
        "not_packaged": NOT_PACKAGED,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    shutil.copyfile(manifest_path, a.stage / "manifest.json")
    total = sum(m["bytes"] for m in manifest["models"])
    print(f"manifest: {len(manifest['models'])} models, {total / 2**30:.1f} GiB -> {manifest_path}")


if __name__ == "__main__":
    main()
