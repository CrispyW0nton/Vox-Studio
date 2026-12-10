from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import runpy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    import vox_private
except ModuleNotFoundError:
    from tools import vox_private


TRAINING_SAMPLE_RATE = 16_000
MIN_DURATION_SECONDS = 1.0
MAX_DURATION_SECONDS = 15.0
MIN_WORDS = 3
VALIDATION_BUCKET = 0
SPLIT_BUCKETS = 10
SOURCE_CONFIG = "voxcpm_finetune_sources.json"


@dataclass(frozen=True)
class VoiceSource:
    name: str
    audio_root: Path
    tlk_path: Path | None = None
    dlg_path: Path | None = None
    voiceover_prefix: str = ""
    excluded_globs: tuple[str, ...] = ()
    dialogue_manifest: Path | None = None
    transcript: Path | None = None
    dialogue_reader: Path | None = None


@dataclass(frozen=True)
class TrainingSample:
    source_audio: Path
    text: str
    duration_seconds: float


def default_sources() -> dict[str, VoiceSource]:
    config = vox_private.load_json(SOURCE_CONFIG, {})
    base = vox_private.config_path(SOURCE_CONFIG).parent
    sources = {}
    for slug, entry in config.get("sources", {}).items():
        fields = entry.copy()
        fields.setdefault("dialogue_reader", config.get("dialogue_reader"))
        for key in ("audio_root", "tlk_path", "dlg_path", "dialogue_manifest",
                    "transcript", "dialogue_reader"):
            if fields.get(key):
                fields[key] = base / Path(os.path.expandvars(fields[key])).expanduser()
        fields["excluded_globs"] = tuple(fields.get("excluded_globs", ()))
        sources[slug] = VoiceSource(**fields)
    return sources


def clean_dialogue_text(text: str) -> str:
    cleaned = re.sub(r"\{[^{}]*\}", " ", text)
    cleaned = re.sub(r"\[[^\[\]]*\]", " ", cleaned)
    cleaned = re.sub(r"::.*?::", " ", cleaned)
    cleaned = cleaned.replace("\r", " ").replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\"")
    return cleaned


def is_usable_dialogue(text: str) -> bool:
    if not text or "::" in text:
        return False
    words = re.findall(r"[A-Za-z0-9']+", text)
    if len(words) < MIN_WORDS:
        return False
    return any(re.search(r"[A-Za-z]", word) for word in words)


def is_excluded_name(path: Path, globs: tuple[str, ...]) -> bool:
    name = path.name.casefold()
    return any(Path(name).match(pattern.casefold()) for pattern in globs)


def split_name(source_audio: Path) -> str:
    digest = hashlib.sha256(source_audio.stem.casefold().encode("utf-8")).digest()
    return (
        "validation"
        if int.from_bytes(digest[:4], "big") % SPLIT_BUCKETS == VALIDATION_BUCKET
        else "train"
    )


def read_transcript(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}

    def add_row(row: object, line: int) -> None:
        if (not isinstance(row, dict) or not isinstance(row.get("file"), str)
                or not row["file"].strip() or not isinstance(row.get("text"), str)):
            raise ValueError(f"{path}:{line}: expected file and text fields.")
        stem = Path(row["file"].strip()).stem.casefold()
        if stem in mapping:
            raise ValueError(f"{path}:{line}: duplicate transcript filename {row['file']!r}.")
        mapping[stem] = clean_dialogue_text(row["text"])

    with path.open(encoding="utf-8-sig", newline="") as handle:
        suffix = path.suffix.casefold()
        if suffix == ".csv":
            reader = csv.DictReader(handle)
            if not {"file", "text"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{path}: expected file and text columns.")
            for row in reader:
                add_row(row, reader.line_num)
        elif suffix == ".jsonl":
            for line, value in enumerate(handle, start=1):
                if value.strip():
                    add_row(json.loads(value), line)
        else:
            raise ValueError(f"{path}: expected a CSV or JSONL transcript.")
    return mapping


def read_dialogue_mapping(source: VoiceSource) -> dict[str, str]:
    if source.transcript is not None:
        return read_transcript(source.transcript)

    if source.dialogue_manifest is not None:
        if not source.dialogue_manifest.is_file():
            raise RuntimeError(
                f"Character dialogue manifest is missing: {source.dialogue_manifest}"
            )
        manifest = json.loads(source.dialogue_manifest.read_text(encoding="utf-8"))
        entries = manifest.get("entries", {})
        if not isinstance(entries, dict):
            raise RuntimeError("Character dialogue manifest entries are invalid.")
        return {
            Path(str(filename)).stem.casefold(): clean_dialogue_text(
                str(value.get("text", ""))
            )
            for filename, value in entries.items()
            if isinstance(value, dict) and str(value.get("text", "")).strip()
        }

    if source.tlk_path is None:
        raise ValueError(f"{source.name}: configure a transcript or an exact dialogue source.")
    reader = source.dialogue_reader
    if reader is None:
        # Also support sources constructed directly by callers with a configured reader.
        configured = vox_private.load_json(SOURCE_CONFIG, {}).get("dialogue_reader")
        if configured:
            reader = (vox_private.config_path(SOURCE_CONFIG).parent
                      / Path(os.path.expandvars(configured)).expanduser())
    if reader is None:
        raise ValueError(f"{source.name}: configure a reader for the dialogue source.")
    read_dialogue = runpy.run_path(str(reader))["read_dialogue"]
    return read_dialogue(
        source.tlk_path, source.dlg_path, source.voiceover_prefix, clean_dialogue_text
    )


def load_and_prepare_audio(path: Path) -> tuple[np.ndarray, float] | None:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if not mono.size or not np.all(np.isfinite(mono)):
        return None

    threshold = max(float(np.max(np.abs(mono))) * 0.01, 1e-4)
    active = np.flatnonzero(np.abs(mono) >= threshold)
    if active.size:
        padding = int(sample_rate * 0.12)
        start = max(0, int(active[0]) - padding)
        end = min(len(mono), int(active[-1]) + padding + 1)
        mono = mono[start:end]

    duration = len(mono) / float(sample_rate)
    if duration < MIN_DURATION_SECONDS or duration > MAX_DURATION_SECONDS:
        return None

    rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-12))
    clipping_ratio = float(np.mean(np.abs(mono) >= 0.995))
    active_ratio = float(np.mean(np.abs(mono) >= max(rms * 0.35, 0.004)))
    if rms < 0.004 or clipping_ratio > 0.01 or active_ratio < 0.18:
        return None

    if sample_rate != TRAINING_SAMPLE_RATE:
        divisor = math.gcd(sample_rate, TRAINING_SAMPLE_RATE)
        mono = resample_poly(
            mono,
            TRAINING_SAMPLE_RATE // divisor,
            sample_rate // divisor,
        )
    return mono.astype(np.float32, copy=False), duration


def collect_samples(
    source: VoiceSource,
    mapping: dict[str, str],
) -> tuple[list[TrainingSample], dict[str, int]]:
    samples: list[TrainingSample] = []
    stats = {
        "audio_files": 0,
        "missing_transcript": 0,
        "excluded": 0,
        "unusable_text": 0,
        "unusable_audio": 0,
    }
    for path in sorted(source.audio_root.glob("*.wav")):
        stats["audio_files"] += 1
        if is_excluded_name(path, source.excluded_globs):
            stats["excluded"] += 1
            continue
        text = mapping.get(path.stem.casefold(), "")
        if not text:
            stats["missing_transcript"] += 1
            continue
        if not is_usable_dialogue(text):
            stats["unusable_text"] += 1
            continue
        prepared = load_and_prepare_audio(path)
        if prepared is None:
            stats["unusable_audio"] += 1
            continue
        _, duration = prepared
        samples.append(TrainingSample(path, text, duration))
    return samples, stats


def write_dataset(
    source: VoiceSource,
    output_root: Path,
    mapping: dict[str, str],
) -> dict:
    samples, stats = collect_samples(source, mapping)
    if not samples:
        raise RuntimeError(f"No usable {source.name} training samples were found.")

    audio_root = output_root / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, list[dict]] = {"train": [], "validation": []}
    for sample in samples:
        prepared = load_and_prepare_audio(sample.source_audio)
        if prepared is None:
            continue
        audio, duration = prepared
        target = audio_root / f"{sample.source_audio.stem}.wav"
        sf.write(target, audio, TRAINING_SAMPLE_RATE, subtype="PCM_16")
        split = split_name(sample.source_audio)
        manifests[split].append(
            {
                "audio": str(target.resolve()),
                "text": sample.text,
                "duration": round(duration, 4),
                "dataset_id": 0,
            }
        )

    for split, entries in manifests.items():
        manifest_path = output_root / f"{split}.jsonl"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
            for entry in entries:
                handle.write(json.dumps(entry, ensure_ascii=True) + "\n")

    summary = {
        "voice": source.name,
        "sample_rate": TRAINING_SAMPLE_RATE,
        "train_samples": len(manifests["train"]),
        "validation_samples": len(manifests["validation"]),
        "total_duration_seconds": round(
            sum(entry["duration"] for entries in manifests.values() for entry in entries),
            2,
        ),
        "source": {
            "audio_root": str(source.audio_root),
            "tlk_path": str(source.tlk_path) if source.tlk_path else "",
            "dlg_path": str(source.dlg_path) if source.dlg_path else "",
        },
        "filter_stats": stats,
    }
    if source.transcript is not None:
        summary["source"]["transcript"] = str(source.transcript)
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def write_training_config(
    output_root: Path,
    engine_root: Path,
    max_steps: int,
) -> Path:
    snapshots_root = engine_root / "cache" / "models--openbmb--VoxCPM2" / "snapshots"
    snapshots = sorted(path for path in snapshots_root.glob("*") if path.is_dir())
    if not snapshots:
        raise RuntimeError(f"The local VoxCPM2 model was not found under {snapshots_root}.")
    config_path = output_root / "train_lora.yaml"
    values = {
        "pretrained_path": str(snapshots[-1].resolve()),
        "train_manifest": str((output_root / "train.jsonl").resolve()),
        "val_manifest": str((output_root / "validation.jsonl").resolve()),
        "save_path": str((output_root / "checkpoints").resolve()),
        "tensorboard": str((output_root / "logs").resolve()),
    }
    config = "\n".join(
        (
            f"pretrained_path: {json.dumps(values['pretrained_path'])}",
            f"train_manifest: {json.dumps(values['train_manifest'])}",
            f"val_manifest: {json.dumps(values['val_manifest'])}",
            "sample_rate: 16000",
            "out_sample_rate: 48000",
            "batch_size: 1",
            "grad_accum_steps: 8",
            "num_workers: 0",
            f"num_iters: {max_steps}",
            "log_interval: 10",
            "valid_interval: 250",
            "save_interval: 250",
            "learning_rate: 0.0001",
            "weight_decay: 0.01",
            "warmup_steps: 100",
            f"max_steps: {max_steps}",
            "max_batch_tokens: 4096",
            "max_grad_norm: 1.0",
            f"save_path: {json.dumps(values['save_path'])}",
            f"tensorboard: {json.dumps(values['tensorboard'])}",
            "lambdas:",
            "  loss/diff: 1.0",
            "  loss/stop: 1.0",
            "lora:",
            "  enable_lm: true",
            "  enable_dit: true",
            "  enable_proj: false",
            "  r: 32",
            "  alpha: 32",
            "  dropout: 0.0",
            "",
        )
    )
    config_path.write_text(config, encoding="utf-8")
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare audio and transcripts for VoxCPM2 fine-tuning."
    )
    sources = default_sources()
    parser.add_argument("--voice", choices=tuple(sources), required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ["LOCALAPPDATA"]) / "VoxStudio" / "voxcpm_training",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    arguments = parser.parse_args()
    source = sources[arguments.voice]
    output_root = arguments.output_root / arguments.voice
    output_root.mkdir(parents=True, exist_ok=True)
    mapping = read_dialogue_mapping(source)
    summary = write_dataset(source, output_root, mapping)
    engine_root = Path(os.environ["LOCALAPPDATA"]) / "VoxStudio" / "engines" / "voxcpm2"
    summary["training_config"] = str(
        write_training_config(output_root, engine_root, arguments.max_steps)
    )
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
