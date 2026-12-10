"""Verify the source snapshot and character selection without loading models."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / 'tools/character_lab'


class CharacterLabSourceTests(unittest.TestCase):
    def test_complete_source_snapshot(self):
        manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['schemaVersion'], 1)
        self.assertEqual(len(manifest['files']), 63)
        names = set()
        for entry in manifest['files']:
            name = PurePosixPath(entry['path'])
            self.assertFalse(name.is_absolute())
            self.assertNotIn('..', name.parts)
            self.assertIn(name.parts[0], ('lab', 'characters'))
            self.assertEqual(name.suffix, '.py')
            self.assertNotIn(str(name), names)
            names.add(str(name))
            path = ROOT / str(name)
            self.assertFalse(path.is_symlink())
            raw = path.read_bytes()
            self.assertEqual(len(raw), entry['bytes'], str(name))
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry['sha256'], str(name))
            self.assertIs(entry['syntax'], True)
            ast.parse(raw.decode('utf-8-sig'), str(name))
        actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*.py')}
        self.assertEqual(actual, names)

    def test_character_config_selection(self):
        config_spec = importlib.util.spec_from_file_location("lab_character", ROOT / "characters" / "character.py")
        character = importlib.util.module_from_spec(config_spec)
        config_spec.loader.exec_module(character)

        with tempfile.TemporaryDirectory(dir=ROOT) as scratch, patch.dict(
                os.environ, {"VOX_PRIVATE_DIR": scratch, "VOICE_LAB_CHARACTER": ""}):
            with self.assertRaisesRegex(ValueError, "Set VOICE_LAB_CHARACTER"):
                character.load()
            with self.assertRaises(ValueError):
                character.load("../juno")

            for slug, name in (("juno", "Juno Hale"), ("rook", "Rook Varen"), ("sela", "Sela Quorin")):
                with self.subTest(slug=slug):
                    config = character.load(slug)
                    self.assertEqual(config["display_name"], name)
                    self.assertEqual(config["lab"], ROOT / "characters" / "example-data" / slug)

            private = Path(scratch) / "tools" / "character_lab" / "characters" / "juno.json"
            private.parent.mkdir(parents=True)
            private.write_text(json.dumps({"display_name": "Juno Hale", "lab": "private-lab"}), encoding="utf-8")
            with patch.dict(os.environ, {"VOICE_LAB_CHARACTER": "juno"}):
                self.assertEqual(character.load()["lab"], private.parent / "private-lab")


if __name__ == '__main__':
    unittest.main()
