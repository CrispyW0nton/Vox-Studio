from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "tools" / "prepare_voxcpm_profiles.py"
)
SPEC = importlib.util.spec_from_file_location("prepare_voxcpm_profiles", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class AdapterCorpusTests(unittest.TestCase):
    def test_fictional_examples_are_the_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ, {"VOX_PRIVATE_DIR": temp_dir}
        ):
            specs = MODULE.default_specs()

        self.assertEqual([spec.name for spec in specs], ["Juno Hale", "Rook Varen", "Sela Quorin"])
        self.assertEqual(specs[0].primary_prompt.name, "reference.wav")
        self.assertTrue(specs[0].primary_prompt_text.startswith("I fixed the coolant valve."))

    def test_private_profile_resolves_paths_and_preserves_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ, {"VOX_PRIVATE_DIR": temp_dir, "VOX_TEST_AUDIO": temp_dir}
        ):
            root = Path(temp_dir)
            takes = root / "takes"
            takes.mkdir()
            (takes / "line.opus").touch()
            (takes / "outtake.wav").touch()
            (root / "voxcpm_profiles.json").write_text(json.dumps({
                "action_decoder": "tools/decode.py",
                "profiles": [{
                    "name": "Juno Hale",
                    "voice_ids": ["juno", "juno-alias"],
                    "sources": ["corpus"],
                    "source_globs": [{"root": "takes", "pattern": "*.opus"}],
                    "primary_prompt": "$VOX_TEST_AUDIO/calm.wav",
                    "primary_prompt_text": "That should buy us time.",
                    "style_anchor_count": 27,
                    "lora_training_name": "juno",
                    "delivery_profile": "juno",
                    "vocal_actions": [{
                        "name": "laugh", "source": "chuckle.wav",
                        "tags": ["dry"], "end_seconds": 0.7,
                    }],
                }],
            }), encoding="utf-8")

            (spec,) = MODULE.default_specs()

        self.assertEqual(spec.voice_ids, ("juno", "juno-alias"))
        self.assertEqual(spec.sources, (root / "corpus", takes / "line.opus"))
        self.assertEqual(spec.primary_prompt, root / "calm.wav")
        self.assertEqual(spec.primary_prompt_text, "That should buy us time.")
        self.assertEqual(spec.style_anchor_count, 27)
        self.assertEqual(spec.lora_training_name, "juno")
        self.assertEqual(spec.delivery_profile, "juno")
        self.assertEqual(spec.action_decoder, root / "tools/decode.py")
        self.assertEqual(spec.vocal_actions[0].source, root / "chuckle.wav")
        self.assertEqual(spec.vocal_actions[0].tags, ("dry",))
        self.assertEqual(spec.vocal_actions[0].end_seconds, 0.7)

    def test_rejects_adapter_without_training_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            current = Path(temp_dir) / "JunoExact"
            current.mkdir()

            matches = MODULE.training_matches_profile_sources(
                current.parent / "missing-summary.json",
                (current,),
            )

        self.assertFalse(matches)

    def test_rejects_adapter_trained_from_a_superseded_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            current = root / "JunoExact"
            old = root / "JunoDecoded"
            current.mkdir()
            summary = root / "summary.json"
            summary.write_text(
                json.dumps({"source": {"audio_root": str(old)}}),
                encoding="utf-8",
            )

            matches = MODULE.training_matches_profile_sources(summary, (current,))

        self.assertFalse(matches)

    def test_accepts_adapter_trained_from_the_current_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            current = Path(temp_dir) / "JunoExact"
            current.mkdir()
            summary = current.parent / "summary.json"
            summary.write_text(
                json.dumps({"source": {"audio_root": str(current)}}),
                encoding="utf-8",
            )

            matches = MODULE.training_matches_profile_sources(summary, (current,))

        self.assertTrue(matches)

    def test_rejects_malformed_training_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            current = Path(temp_dir) / "JunoExact"
            current.mkdir()
            summary = current.parent / "summary.json"
            summary.write_text("{not-json", encoding="utf-8")

            matches = MODULE.training_matches_profile_sources(summary, (current,))

        self.assertFalse(matches)

    def test_rejects_checkpoint_older_than_prepared_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "latest"
            checkpoint.mkdir()
            weights = checkpoint / "lora_weights.safetensors"
            config = checkpoint / "lora_config.json"
            summary = root / "summary.json"
            weights.write_bytes(b"old weights")
            config.write_text("{}", encoding="utf-8")
            summary.write_text("{}", encoding="utf-8")
            now = time.time_ns()
            old = now - 10_000_000_000
            os.utime(weights, ns=(old, old))
            os.utime(config, ns=(old, old))
            os.utime(summary, ns=(now, now))

            matches = MODULE.checkpoint_matches_training_summary(
                checkpoint,
                summary,
            )

        self.assertFalse(matches)

    def test_accepts_checkpoint_written_after_prepared_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "latest"
            checkpoint.mkdir()
            summary = root / "summary.json"
            summary.write_text("{}", encoding="utf-8")
            now = time.time_ns()
            os.utime(summary, ns=(now, now))
            for name in ("lora_weights.safetensors", "lora_config.json"):
                artifact = checkpoint / name
                artifact.write_bytes(b"new")
                newer = now + 10_000_000_000
                os.utime(artifact, ns=(newer, newer))

            matches = MODULE.checkpoint_matches_training_summary(
                checkpoint,
                summary,
            )

        self.assertTrue(matches)


if __name__ == "__main__":
    unittest.main()
