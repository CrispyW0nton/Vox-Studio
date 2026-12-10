from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "tools" / "prepare_voxcpm_finetune.py"
)
SPEC = importlib.util.spec_from_file_location("prepare_voxcpm_finetune", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class DialogueCleaningTests(unittest.TestCase):
    def test_example_sources_use_transcripts_without_dialogue_resources(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ, {"VOX_PRIVATE_DIR": temp_dir}
        ):
            sources = MODULE.default_sources()

        self.assertEqual(set(sources), {"juno", "rook", "sela"})
        self.assertEqual(sources["juno"].transcript.name, "juno.csv")
        self.assertEqual(sources["rook"].transcript.name, "rook.jsonl")
        self.assertIsNone(sources["juno"].tlk_path)

    def test_private_sources_build_a_dataset_from_csv_and_jsonl(self) -> None:
        text = "Captain, the bay is clear."
        for suffix, transcript in (
            ("csv", f'file,text\nLine.WAV,"{text}"\n'),
            ("jsonl", json.dumps({"file": "Line.WAV", "text": text}) + "\n"),
        ):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as temp_dir, patch.dict(
                os.environ, {"VOX_PRIVATE_DIR": temp_dir}
            ):
                root = Path(temp_dir)
                (root / "audio").mkdir()
                audio = np.tile(np.array([0.12, -0.12], dtype=np.float32), 16_000)
                sf.write(root / "audio/line.wav", audio, 16_000)
                transcript_path = root / f"rook.{suffix}"
                transcript_path.write_text(transcript, encoding="utf-8-sig")
                (root / "voxcpm_finetune_sources.json").write_text(json.dumps({
                    "sources": {"rook": {
                        "name": "Rook Varen",
                        "audio_root": "audio",
                        "transcript": transcript_path.name,
                    }},
                }), encoding="utf-8")

                sources = MODULE.default_sources()
                self.assertEqual(tuple(sources), ("rook",))
                source = sources["rook"]
                self.assertEqual(source.audio_root, root / "audio")
                output = root / "output"
                summary = MODULE.write_dataset(source, output, MODULE.read_dialogue_mapping(source))
                split = MODULE.split_name(Path("line.wav"))
                entry = json.loads((output / f"{split}.jsonl").read_text(encoding="utf-8"))

                self.assertEqual(entry["text"], text)
                self.assertTrue(Path(entry["audio"]).is_file())
                self.assertEqual(summary["source"]["transcript"], str(transcript_path))
                self.assertEqual(summary["filter_stats"]["missing_transcript"], 0)

    def test_removes_acting_directions_but_preserves_dialogue(self) -> None:
        text = (
            "{Incredulous, during a fight}Captain, I think you've got "
            "more important things to worry about. [Rook turns away]"
        )

        self.assertEqual(
            MODULE.clean_dialogue_text(text),
            "Captain, I think you've got more important things to worry about.",
        )

    def test_rejects_nonverbal_and_too_short_lines(self) -> None:
        self.assertFalse(MODULE.is_usable_dialogue("::Laughs::"))
        self.assertFalse(MODULE.is_usable_dialogue("Yes, General."))
        self.assertTrue(MODULE.is_usable_dialogue("Yes, General, I understand."))

    def test_split_is_deterministic(self) -> None:
        path = Path("rook_flight_012.wav")

        self.assertEqual(MODULE.split_name(path), MODULE.split_name(path))
        self.assertIn(MODULE.split_name(path), {"train", "validation"})

    def test_training_config_uses_local_model_and_windows_safe_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "training data"
            snapshot = (
                root
                / "engine"
                / "cache"
                / "models--openbmb--VoxCPM2"
                / "snapshots"
                / "model"
            )
            output.mkdir(parents=True)
            snapshot.mkdir(parents=True)

            path = MODULE.write_training_config(output, root / "engine", 750)
            config = path.read_text(encoding="utf-8")

        self.assertIn(f"pretrained_path: {MODULE.json.dumps(str(snapshot))}", config)
        self.assertIn("batch_size: 1", config)
        self.assertIn("num_workers: 0", config)
        self.assertIn("max_steps: 750", config)

    def test_reads_exact_dialogue_manifest_for_character_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "dialogue_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "entries": {
                            "sela_station_006.wav": {
                                "text": "Let the wind settle, and listen for what follows."
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            source = MODULE.VoiceSource(
                name="Sela Quorin",
                audio_root=root,
                tlk_path=root / "dialog.tlk",
                dialogue_manifest=manifest,
            )

            mapping = MODULE.read_dialogue_mapping(source)

        self.assertEqual(
            mapping["sela_station_006"],
            "Let the wind settle, and listen for what follows.",
        )


class AudioPreparationTests(unittest.TestCase):
    def test_resamples_and_trims_clean_speech_like_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "line.wav"
            sample_rate = 48_000
            silence = np.zeros(sample_rate // 2, dtype=np.float32)
            time = np.arange(sample_rate * 2, dtype=np.float32) / sample_rate
            speech = 0.12 * np.sin(2.0 * np.pi * 180.0 * time)
            sf.write(path, np.concatenate((silence, speech, silence)), sample_rate)

            prepared = MODULE.load_and_prepare_audio(path)

        self.assertIsNotNone(prepared)
        audio, duration = prepared
        self.assertAlmostEqual(len(audio) / MODULE.TRAINING_SAMPLE_RATE, duration, delta=0.1)
        self.assertLess(duration, 2.5)

    def test_rejects_static_and_clipped_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "static.wav"
            sf.write(path, np.ones(32_000, dtype=np.float32), 16_000)

            prepared = MODULE.load_and_prepare_audio(path)

        self.assertIsNone(prepared)


if __name__ == "__main__":
    unittest.main()
