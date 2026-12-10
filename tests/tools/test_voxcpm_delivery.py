from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch


SIDECAR_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "voxcpm_sidecar"
sys.path.insert(0, str(SIDECAR_ROOT))

from vox_delivery import (  # noqa: E402
    DeliveryReading,
    apply_pronunciations,
    build_transcription_hotwords,
    canonicalize_transcription,
    delivery_distance,
    detect_delivery,
    load_pronunciations,
    load_sidecar_pronunciations,
    specialize_delivery,
    text_delivery_target,
)

from vox_sidecar_config import private_dir  # noqa: E402


class DeliveryDetectionTests(unittest.TestCase):
    def test_text_delivery_targets_select_distinct_human_performance_shapes(self) -> None:
        natural_features, natural = text_delivery_target("natural")
        reflective_features, reflective = text_delivery_target("reflective")
        resolute_features, resolute = text_delivery_target("resolute")
        urgent_features, urgent = text_delivery_target("urgent")
        wry_features, wry = text_delivery_target("wry")

        self.assertEqual(natural.label, "neutral")
        self.assertEqual(reflective.label, "reflective")
        self.assertEqual(resolute.label, "resolute")
        self.assertEqual(urgent.label, "urgent")
        self.assertEqual(wry.label, "sarcastic")
        self.assertLess(
            reflective_features["characters_per_second"],
            urgent_features["characters_per_second"],
        )
        self.assertGreater(
            urgent_features["pitch_range_semitones"],
            natural_features["pitch_range_semitones"],
        )
        self.assertLess(
            resolute_features["dynamic_db"],
            urgent_features["dynamic_db"],
        )
        self.assertLessEqual(
            resolute_features["energy_slope_db"],
            natural_features["energy_slope_db"] + 0.5,
        )

    def test_detects_calm_without_inventing_emotion(self) -> None:
        reading = detect_delivery(
            {
                "characters_per_second": 14.0,
                "pitch_range_semitones": 4.0,
                "pitch_variation_semitones": 1.5,
                "dynamic_db": 9.0,
                "pause_ratio": 0.08,
                "energy_slope_db": -1.0,
                "terminal_pitch_delta": -1.0,
            },
            "I understand.",
        )

        self.assertEqual(reading.label, "calm")
        self.assertIn("Do not add urgency", reading.instruction)

    def test_detects_urgent_and_questioning_delivery(self) -> None:
        urgent = detect_delivery(
            {
                "characters_per_second": 21.0,
                "pitch_range_semitones": 12.0,
                "pitch_variation_semitones": 4.0,
                "dynamic_db": 18.0,
                "pause_ratio": 0.03,
                "energy_slope_db": 5.0,
                "terminal_pitch_delta": 1.0,
            },
            "Get to the ship now!",
        )
        questioning = detect_delivery(
            {
                "characters_per_second": 15.0,
                "pitch_range_semitones": 7.0,
                "pitch_variation_semitones": 2.5,
                "dynamic_db": 12.0,
                "pause_ratio": 0.08,
                "energy_slope_db": 0.0,
                "terminal_pitch_delta": 4.0,
            },
            "Are you certain",
        )

        self.assertEqual(urgent.label, "urgent")
        self.assertEqual(questioning.label, "questioning")

    def test_detects_reflective_nostalgia_without_calling_it_emphatic(self) -> None:
        reading = detect_delivery(
            {
                "characters_per_second": 15.3,
                "pitch_range_semitones": 9.0,
                "pitch_variation_semitones": 3.6,
                "pitch_slope_semitones": -4.7,
                "dynamic_db": 15.5,
                "pause_ratio": 0.08,
                "energy_slope_db": -3.0,
                "terminal_pitch_delta": -0.7,
            },
            (
                "I wish you the best of luck. I hope you find the happiness "
                "I once knew myself."
            ),
        )

        self.assertEqual(reading.label, "reflective")
        self.assertIn("without adding agitation", reading.instruction)

    def test_history_cannot_change_the_current_phrase_label(self) -> None:
        features = {
            "characters_per_second": 16.2,
            "pitch_range_semitones": 9.0,
            "pitch_variation_semitones": 3.3,
            "pitch_slope_semitones": 0.0,
            "dynamic_db": 15.0,
            "pause_ratio": 0.08,
            "energy_slope_db": 0.0,
            "terminal_pitch_delta": 0.0,
        }
        quiet_history = (
            {
                "characters_per_second": 9.0,
                "pitch_range_semitones": 3.0,
                "dynamic_db": 8.0,
            },
        ) * 8

        without_history = detect_delivery(features, "We should keep moving.")
        with_history = detect_delivery(
            features,
            "We should keep moving.",
            quiet_history,
        )

        self.assertEqual(without_history.label, "neutral")
        self.assertEqual(with_history.label, without_history.label)

    def test_detects_sarcasm_without_marking_sincere_praise(self) -> None:
        features = {
            "characters_per_second": 15.0,
            "pitch_range_semitones": 6.0,
            "pitch_variation_semitones": 2.2,
            "dynamic_db": 13.0,
            "pause_ratio": 0.08,
            "energy_slope_db": 0.0,
            "terminal_pitch_delta": -1.0,
        }

        sarcastic = detect_delivery(
            features,
            "Nice outfit. You really expect me to believe that?",
        )
        sincere = detect_delivery(features, "It is nice to see you again.")

        self.assertEqual(sarcastic.label, "sarcastic")
        self.assertNotEqual(sincere.label, "sarcastic")

    def test_anchor_distance_penalizes_wrong_delivery(self) -> None:
        calm_features = {
            "characters_per_second": 14.0,
            "pitch_range_semitones": 4.0,
            "pitch_variation_semitones": 1.5,
            "dynamic_db": 9.0,
            "pause_ratio": 0.08,
            "energy_slope_db": -1.0,
            "terminal_pitch_delta": -1.0,
            "pitch_slope_semitones": -1.0,
        }
        urgent_features = {
            **calm_features,
            "characters_per_second": 21.0,
            "pitch_range_semitones": 12.0,
            "pitch_variation_semitones": 4.0,
            "dynamic_db": 18.0,
            "pause_ratio": 0.03,
            "energy_slope_db": 5.0,
        }
        calm = detect_delivery(calm_features, "I understand.")
        urgent = detect_delivery(urgent_features, "Move now!")

        matching = delivery_distance(
            calm_features,
            calm_features,
            calm,
            calm,
            "I understand.",
            "I understand.",
        )
        mismatched = delivery_distance(
            calm_features,
            urgent_features,
            calm,
            urgent,
            "I understand.",
            "Move now!",
        )

        self.assertLess(matching, mismatched)

    def test_resolute_is_closer_to_calm_than_urgent(self) -> None:
        resolute_features, resolute = text_delivery_target("resolute")
        calm_features, calm = text_delivery_target("calm")
        urgent_features, urgent = text_delivery_target("urgent")

        calm_distance = delivery_distance(
            resolute_features,
            calm_features,
            resolute,
            calm,
            "We have to keep moving.",
            "Stay focused and keep moving.",
        )
        urgent_distance = delivery_distance(
            resolute_features,
            urgent_features,
            resolute,
            urgent,
            "We have to keep moving.",
            "Move now!",
        )

        self.assertLess(calm_distance, urgent_distance)


class CharacterDeliveryTests(unittest.TestCase):
    FEATURES = {
        "characters_per_second": 15.0,
        "pitch_range_semitones": 8.0,
        "pitch_variation_semitones": 2.8,
        "pitch_slope_semitones": -1.0,
        "dynamic_db": 13.0,
        "pause_ratio": 0.08,
        "energy_slope_db": -1.0,
        "terminal_pitch_delta": -1.0,
    }

    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.private = Path(directory)
        self.enterContext(patch.dict(os.environ, {"VOX_PRIVATE_DIR": directory}))

    def rook_delivery(self, text: str) -> DeliveryReading:
        reading = detect_delivery(self.FEATURES, text)
        return specialize_delivery("ROOK", reading, self.FEATURES, text)

    def test_maps_sela_discovery_to_private_warmth(self) -> None:
        text = "Now that is a good find."
        reading = detect_delivery(self.FEATURES, text)

        specialized = specialize_delivery("sela", reading, self.FEATURES, text)

        self.assertEqual(specialized.label, "warm")
        self.assertIn("private delight", specialized.instruction)

    def test_maps_sela_history_to_intimate_reflection(self) -> None:
        text = "Before the first beacon, ships had to navigate by sound."
        reading = detect_delivery(self.FEATURES, text)

        specialized = specialize_delivery("sela", reading, self.FEATURES, text)

        self.assertEqual(specialized.label, "reflective")
        self.assertIn("one listener", specialized.instruction)
        self.assertIn("final place name clear", specialized.instruction)

    def test_maps_juno_question_to_quiet_curiosity(self) -> None:
        text = "So what happened to the relay?"
        reading = detect_delivery(self.FEATURES, text)

        specialized = specialize_delivery("juno", reading, self.FEATURES, text)

        self.assertEqual(specialized.label, "questioning")
        self.assertIn("thought form just before the words", specialized.instruction)
        self.assertIn("without a forced upward ending", specialized.instruction)

    def test_maps_juno_wonder_to_focused_attention(self) -> None:
        text = "Look at the lights. The relay is running again."
        reading = detect_delivery(self.FEATURES, text)

        specialized = specialize_delivery("juno", reading, self.FEATURES, text)

        self.assertEqual(specialized.label, "warm")
        self.assertIn("focused attention", specialized.instruction)

    def test_maps_rook_sarcasm_to_dry_wry_skepticism(self) -> None:
        reading = self.rook_delivery("So they put the relay underwater? Wonderful.")

        self.assertEqual(reading.label, "wry")
        self.assertIn("rather than playful", reading.instruction)

    def test_keeps_rook_concern_distinct_from_sarcasm(self) -> None:
        reading = self.rook_delivery("Are you sure about this? What if Juno is inside?")

        self.assertEqual(reading.label, "guarded")
        self.assertIn("without turning the question into sarcasm", reading.instruction)

    def test_maps_rook_guarded_distrust(self) -> None:
        reading = specialize_delivery(
            "rook",
            DeliveryReading("reflective", "", 0.5, 0.5, 0.5),
            self.FEATURES,
            "That sounded like evasion to me.",
        )

        self.assertEqual(reading.label, "guarded")

    def test_maps_rook_contained_grief(self) -> None:
        reading = self.rook_delivery("My family used to wait for me on this pier.")

        self.assertEqual(reading.label, "wounded")

    def test_matches_either_feature_bound_for_grief(self) -> None:
        reading = DeliveryReading("neutral", "", 0.5, 0.7, 0.7)
        text = "My family used to wait for me on this pier."
        features = {**self.FEATURES, "energy_slope_db": 2.1}

        self.assertIs(specialize_delivery("rook", reading, features, text), reading)
        self.assertEqual(
            specialize_delivery("rook", reading, {**features, "pause_ratio": 0.10}, text).label,
            "wounded",
        )

    def test_maps_rook_understated_warmth(self) -> None:
        reading = specialize_delivery(
            "rook",
            DeliveryReading("emphatic", "", 0.5, 0.7, 0.7),
            {**self.FEATURES, "energy_slope_db": 6.8},
            "I'm proud of you. The relay is still working.",
        )

        self.assertEqual(reading.label, "warm")

    def test_maps_rook_moral_disapproval(self) -> None:
        reading = self.rook_delivery("This isn't right. They earned a safe landing.")

        self.assertEqual(reading.label, "disapproving")

    def test_maps_rook_protective_resolve(self) -> None:
        reading = self.rook_delivery("We have to rescue Sela before the tide turns.")

        self.assertEqual(reading.label, "resolute")

    def test_does_not_apply_rook_palette_to_other_profiles(self) -> None:
        text = "We have to rescue Sela."
        reading = detect_delivery(self.FEATURES, text)

        self.assertIs(specialize_delivery("juno", reading, self.FEATURES, text), reading)

    def test_private_rules_replace_bundled_rules_and_preserve_reading_values(self) -> None:
        (self.private / "delivery_rules.json").write_text(
            json.dumps({
                "rook": [
                    {"label": "calm", "instruction": "Steady the pace.", "when": [
                        {"pattern": r"\bsteady now\b"},
                    ]},
                    {"label": "warm", "instruction": "Let relief show.", "when": [
                        {"pattern": r"\bsteady now\b"},
                    ]},
                ],
            }),
            encoding="utf-8",
        )
        reading = DeliveryReading("neutral", "Original", 0.4, 0.3, 0.2)

        self.assertEqual(
            specialize_delivery("rook", reading, self.FEATURES, "Steady   now."),
            DeliveryReading("calm", "Steady the pace.", 0.4, 0.3, 0.2),
        )
        self.assertIs(
            specialize_delivery("rook", reading, self.FEATURES, "Wonderful."),
            reading,
        )


class PronunciationTests(unittest.TestCase):
    def test_private_dir_uses_override_then_local_app_data(self) -> None:
        local_app_data = SIDECAR_ROOT / "local-app-data"
        with patch.dict(os.environ, {"VOX_PRIVATE_DIR": "", "LOCALAPPDATA": str(local_app_data)}):
            self.assertEqual(private_dir(), local_app_data / "VoxStudio" / "private")
        override = SIDECAR_ROOT / "other-private"
        with patch.dict(os.environ, {"VOX_PRIVATE_DIR": str(override)}):
            self.assertEqual(private_dir(), override)

    def test_private_lexicon_overrides_case_insensitive_terms_and_adds_hotwords(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "pronunciations.json").write_text(
                json.dumps({
                    "entries": [
                        {"term": "HARROW STATION", "spoken": "Harr-oh Stay-shun"},
                        {
                            "term": "Relay Nine",
                            "spoken": "Ree-lay Nine",
                            "aliases": ["Ostrah", "Beacon Run"],
                        },
                    ],
                    "transcription_hotwords": ["Dock Union"],
                }),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"VOX_PRIVATE_DIR": directory}):
                entries, context = load_sidecar_pronunciations()

        result = apply_pronunciations("Juno Hale left Harrow Station for Relay Nine.", entries)
        self.assertEqual(result.text, "Joo-no Hail left Harr-oh Stay-shun for Ree-lay Nine.")
        self.assertTrue(
            build_transcription_hotwords(entries, context).startswith("Dock Union HARROW STATION ")
        )
        self.assertEqual(
            canonicalize_transcription("Ostrah, Beacon Run, Ostra.", entries),
            "Relay Nine, Relay Nine, Ostra.",
        )
        self.assertEqual(sum(entry.term.casefold() == "harrow station" for entry in entries), 1)

    def test_builds_unique_vocabulary_for_transcription(self) -> None:
        entries = load_pronunciations(SIDECAR_ROOT / "pronunciations.json")

        hotwords = build_transcription_hotwords(entries, ("Dock Union", "Ostra", "juno hale"))

        self.assertTrue(hotwords.startswith("Dock Union "))
        self.assertIn("Ostra", hotwords)
        self.assertIn("Juno Hale", hotwords)
        self.assertIn("Sela Quorin", hotwords)
        self.assertIn("Harrow Station", hotwords)
        self.assertEqual(hotwords.casefold().count("juno hale"), 1)
        self.assertNotIn("Juneau Hale", hotwords)
        self.assertNotIn("Sela Korin", hotwords)

    def test_canonicalizes_known_asr_variants_only(self) -> None:
        entries = load_pronunciations(SIDECAR_ROOT / "pronunciations.json")

        result = canonicalize_transcription(
            "Juneau Hale met Sela Korin on Ostrah beside the carton.",
            entries,
        )

        self.assertEqual(result, "Juno Hale met Sela Quorin on Ostra beside the carton.")

    def test_applies_longest_terms_without_changing_display_text(self) -> None:
        entries = load_pronunciations(SIDECAR_ROOT / "pronunciations.json")
        original = "Sela Quorin met Juno Hale on Ostra before leaving for Harrow Station."

        result = apply_pronunciations(original, entries)

        self.assertEqual(
            result.text,
            "Say-lah Kor-in met Joo-no Hail on OSS-truh before leaving for Hah-row Station.",
        )
        self.assertEqual(result.matched_terms, ("Harrow Station", "Juno Hale", "Sela Quorin", "Ostra"))
        self.assertEqual(
            original,
            "Sela Quorin met Juno Hale on Ostra before leaving for Harrow Station.",
        )

    def test_pronounces_a_character_and_place_without_changing_display_text(self) -> None:
        entries = load_pronunciations(SIDECAR_ROOT / "pronunciations.json")
        original = "Rook Varen returned to Harrow Station."

        result = apply_pronunciations(original, entries)

        self.assertEqual(result.text, "Rook Vair-en returned to Hah-row Station.")
        self.assertEqual(result.matched_terms, ("Harrow Station", "Rook Varen"))
        self.assertEqual(original, "Rook Varen returned to Harrow Station.")

    def test_applies_story_terms_and_preserves_guides_and_aliases(self) -> None:
        entries = load_pronunciations(SIDECAR_ROOT / "pronunciations.json")

        result = apply_pronunciations(
            "Rook called cairnfall a Beacon Run game while a Fennari watched.",
            entries,
        )

        self.assertIn("Kairn fall", result.text)
        self.assertIn("Bee-con Run", result.text)
        self.assertIn("feh-NAH-ree", result.text)
        self.assertIn("Cairnfall", result.matched_terms)
        self.assertIn("Beacon Run", result.matched_terms)
        self.assertIn("Fennari", result.matched_terms)

        cairnfall = next(entry for entry in entries if entry.term == "Cairnfall")
        self.assertEqual(cairnfall.guide, "KAIRN-fall")
        self.assertIn("Cairn Fall", cairnfall.aliases)

        beacon_run = next(entry for entry in entries if entry.term == "Beacon Run")
        self.assertEqual(beacon_run.guide, "BEE-con run")

    def test_applies_plural_pronunciation(self) -> None:
        entries = load_pronunciations(SIDECAR_ROOT / "pronunciations.json")

        result = apply_pronunciations("Two Fennaris entered.", entries)

        self.assertEqual(result.text, "Two feh-NAH-reez entered.")
        self.assertEqual(result.matched_terms, ("Fennaris",))

    def test_does_not_replace_inside_unrelated_words(self) -> None:
        entries = load_pronunciations(SIDECAR_ROOT / "pronunciations.json")
        result = apply_pronunciations("The Ostrahedron is open.", entries)

        self.assertEqual(result.text, "The Ostrahedron is open.")
        self.assertEqual(result.matched_terms, ())

if __name__ == "__main__":
    unittest.main()
