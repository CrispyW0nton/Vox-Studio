# Character laboratory

The lab builds a voice corpus, analyzes its delivery, runs engine-specific
training and rendering recipes, and compares takes. Keep the lab and
characters directories as siblings under tools/character_lab.

Set VOICE_LAB_CHARACTER to the config slug before running a recipe. For
example, in PowerShell:

~~~powershell
$env:VOICE_LAB_CHARACTER = "juno"
py -3.12 -B tools/character_lab/lab/voxcpm/build_ab_spec.py --help
~~~

Put your real config at tools/character_lab/characters/<slug>.json under
VOX_PRIVATE_DIR, which defaults to %LOCALAPPDATA%\VoxStudio\private. The
loader also accepts a local <slug>.json alongside character.py, then falls
back to the bundled <slug>.example.json. Relative data paths resolve next
to the selected config. The fictional examples have placeholder data
locations. Supply your own recordings and transcripts before running the
corpus builder.

The lab field points to a character's corpus and recipe data. The
voice_lab_root field or VOICE_LAB_ROOT points to the engine installations.
Individual recipes document their data files in their module docstrings.
Set corpus_transcript_training_dir to reuse transcripts from a previous
Vox training folder. For listening reviews, listening_ab can select a
script relative to lab, a new_line_prefix, an ordered list of heldout_lines,
and a baseline_adapter. Set delivery_rate_limits to the lower and upper
speaking rates used by the sweep and A/B tools.

SOURCE_MANIFEST.json records the byte count and SHA-256 of every Python
source in the snapshot. Verify the hashes and syntax without loading any
models by running:

~~~powershell
py -3.12 -B -m unittest discover -s tests/tools -p "test_character_lab_snapshot.py"
~~~

Upstream engine revisions are recorded in UPSTREAM_REVISIONS.json.
See the [recovery instructions](../../docs/RECOVERY.md) for installation details.
