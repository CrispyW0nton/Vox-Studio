# Personality engine

Generic text to speech reads lines. A character *talks*: at their own pace, with their own pitch movement, pauses,
habits and emotional range. The personality engine measures that from the character's original recordings and
turns it into instructions a render can follow.

Everything runs locally on the CPU at below-normal priority. Source audio and corpora are only read.

## Pipeline

| Stage | Command | Runs in | Writes |
|---|---|---|---|
| 0. Clip list | `python -m vox_personality inputs <char>` | any Python 3.12+ | `inputs/<char>.jsonl` |
| 1. Delivery pass | `python -m vox_personality delivery <char>` | the VoxCPM sidecar venv | `features/<char>.jsonl` |
| 2. Emotion pass (optional) | `python -m vox_personality emotion <char>` | the character-lab eval venv | `emotion/<char>.jsonl` |
| 3. Profile | `python -m vox_personality build <char>` | Python + numpy | `<char>/voice_personality.json`, `emotion_delivery_map.json`, `VOICE_PERSONALITY.md`, `index.json` |

`all` runs stages 0, 1 and 3. Run the commands from this folder, or put it on `PYTHONPATH`.

- **Delivery pass:** Vox's own `style_features` and `detect_delivery`, using the character's *own* clips as the
  baseline, plus `specialize_delivery` rules and the absolute pitch register (librosa yin).
- **Emotion pass:** emotion2vec+ base (9 classes and a 768-d embedding). The classes are descriptive; the model was
  trained on everyday speech, and its `angry` often means "loud and forceful" in game VO.
- **Profile:** per-label medians, intensity, the delivery x emotion table, pacing, text habits (questions, ellipses,
  contractions, distinctive words and phrases by log-odds against the other characters), signature interjections
  to splice, and one recipe per label with up to six diverse reference clips. Held-out test clips, other speakers,
  radio-filtered lines and clips outside 2.5-12 s are never references.

## Workspace

The default workspace is `%LOCALAPPDATA%\VoxStudio\personality_profiles`; `--workspace` or `VOX_PERSONALITY_DIR`
changes it. The Characters page in the app reads the same folder (or the one you choose there).

```text
characters.json         who to profile and where their clips are (see examples/workspace/characters.json)
notes/<char>.json       hand-written personality prose, per-label instructions, text-cue regexes
inputs/ features/ emotion/   stage outputs
<char>/                 the profile, the render map and a readable summary
index.json              every built character
```

A character's clips come from either a lab `corpus.jsonl` (`id, audio, text, split, wer, kind, channel ...`) or
folders with a `dialogue_manifest.json` (from `tools/prepare_kotor_character_corpus.py`). Only profile voices you
own or have permission to use.

## Directing new lines

```powershell
python -m vox_personality suggest mira "You touched the manifold, didn't you?"
python -m vox_personality typical mira --n 6
python -m vox_personality plan mira examples/lines.example.json
python -m vox_personality pick scores.json --mos-floor 2.57
```

- **suggest** picks a recipe: a text cue from the notes, then `question` for questions, then the everyday voice.
- **typical** returns the clips closest to the character's medians on pace, pitch level and movement, pauses and
  dynamics, one per scene. New companion lines are judged against how a character talks *on average*, so continue
  these clips unless a line needs a specific emotion.
- **plan** splits lines into sentences with a delivery each, questions labelled `question`, gaps from punctuation
  and stage directions, and written beats such as "Heh." turned into splices of the real sound. Use `--whole-line`
  for characters who sound "too variant" when split.
- **pick** chooses one take per line: word check first, then a naturalness floor, drift rejection (level drop
  *and* darker timbre), then the delivery closest to the character's average, with rushed and flat takes
  penalised and rising endings preferred for questions. The listener still has the final say.

Profiles inform delivery only. An approved clone recipe (identity clip, LoRA step, cfg, mastering chain) is never
changed by a profile.
