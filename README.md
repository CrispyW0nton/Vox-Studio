<p align="center">
  <img src="docs/images/hero.jpg" alt="Vox Studio" width="100%">
</p>

<h1 align="center">Vox Studio</h1>

<p align="center"><b>Every character, in their own voice.</b><br>
A Windows studio for game dialogue: clone voices, measure how each character really talks, and direct new
lines with personality-aware delivery, rendered locally on your own GPU.</p>

## What Vox Studio does

| | |
|---|---|
| **Characters and personality** | The personality engine measures a character's original lines (pace, pitch, pauses, dynamics, intensity, emotion) and builds a profile with one *delivery recipe* per emotion: which native delivery to ask for, the instruction to give the model and which original clips to condition on. The Characters page shows all of it and sends a recipe to Text to Speech in one click. |
| **Directed text to speech** | VoxCPM2 renders lines locally with twelve native deliveries (natural, calm, measured, reflective, warm, wry, guarded, wounded, resolute, urgent, questioning, sarcastic), stage directions such as `*sighs*` performed from the character's own vocal-action clips, story-direction previews and a pinned pronunciation lexicon. ElevenLabs is available as a cloud option. |
| **Sentence-level layering** | Long multi-sentence takes flatten questions and drift "far away". Vox splits a line into sentences, gives each the delivery that fits it (questions rise), splices real laughs and grunts instead of spelling them, and lays the takes back together with natural gaps. |
| **Take picking** | Takes are word-checked first, held to a naturalness floor, rejected when they drift, then ranked by closeness to the character's *average* delivery (rushed and flat takes cost more). You still make the final call by ear. |
| **Voice cloning and training** | Clone from a few seconds of reference, train character LoRA adapters for VoxCPM2 and RVC voices, and audition VoxCPM2, Chatterbox, Qwen3-TTS, IndexTTS and GPT-SoVITS side by side in Voice Lab. |
| **Live performance** | Live Mic converts your voice in real time (local RVC or Seed-VC Performance Mirror, or ElevenLabs speech-to-speech), following your timing, pauses and pitch. |
| **Game dialogue workflow** | Projects, script import (Fountain, Ren'Py, Yarn, CSV, plain text), character assignment, takes with stars and MP3 export, and a dialogue timeline. |
| **Automation** | A local MCP server lets Claude, Codex or any MCP client preview and render takes offline, with receipts and rollback. |

## Quick start

1. **Build** (Windows 10/11, Visual Studio 2022, CMake 3.27+, vcpkg):

   ```powershell
   git clone https://github.com/CrispyW0nton/Vox-Studio.git
   cd Vox-Studio
   cmake --preset windows-msvc-release
   cmake --build --preset windows-msvc-release
   & 'C:\_b\voxstudio\r\Release\VoxStudio.exe'
   ```

   Full requirements and the test setup are under [Requirements](#requirements) below.

2. **Get the models** from the [`models-v1` release](https://github.com/CrispyW0nton/Vox-Studio/releases/tag/models-v1). The script downloads, joins and verifies them and puts each one where its engine looks:

   ```powershell
   ./tools/fetch_models.ps1 -List                  # what is available
   ./tools/fetch_models.ps1 -Models voxcpm2,faster-whisper-base-en
   ./tools/fetch_models.ps1                        # everything (about 20 GB)
   ```

3. **Install the VoxCPM2 runtime** once: `./tools/install_voxcpm_runtime.ps1` (an isolated Python 3.12 + CUDA environment under `%LOCALAPPDATA%\VoxStudio\engines\voxcpm2`).

4. **Profile a character** (optional) with the [personality engine](personality/README.md), then open **Characters** in the app.

## Models

Third-party pretrained models are redistributed unchanged under their own licences in the
[`models-v1` release](https://github.com/CrispyW0nton/Vox-Studio/releases/tag/models-v1).
Hashes, revisions and the file list are in [`models/manifest.json`](models/manifest.json), and licence texts are in [`models/licenses`](models/licenses).

| Model | Used for | Licence | In the release |
|---|---|---|---|
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Main TTS and cloning engine | Apache-2.0 | yes |
| [faster-whisper base.en](https://huggingface.co/Systran/faster-whisper-base.en) | Live phrase transcription | MIT | yes |
| [faster-whisper large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) | Reference transcripts, word checks | MIT | yes |
| [Chatterbox](https://huggingface.co/ResembleAI/chatterbox) | Expressive audition engine | MIT | yes |
| [Dia 1.6B](https://huggingface.co/nari-labs/Dia-1.6B-0626) | Vocal actions (laughs, sighs) | Apache-2.0 | yes |
| [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Audition engine | Apache-2.0 | yes |
| [RVC HuBERT, RMVPE, pretrained v2](https://huggingface.co/lj1995/VoiceConversionWebUI) | Live conversion, RVC training | MIT | yes |
| [IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5) | Narration auditions (optional) | bilibili model licence | no, licence forbids redistribution |
| [emotion2vec+ base](https://huggingface.co/emotion2vec/emotion2vec_plus_base) | Personality emotion pass (optional) | FunASR model licence | no, install from upstream |
| [UTMOSv2](https://huggingface.co/sarulab-speech/UTMOSv2) | Naturalness score in the take picker | MIT | no, the `utmosv2` package downloads it |
| [WavLM base plus SV](https://huggingface.co/microsoft/wavlm-base-plus-sv) | Speaker similarity | none stated | no |
| [Seed-VC](https://github.com/Plachtaa/seed-vc) | Performance Mirror | GPL-3.0 | no, `setup_performance_mirror.ps1` installs it |

Voices you clone or train belong to you and the people you recorded. They are never part of this repository or
its releases. Only clone voices you own or have permission to use.

## Personality engine

`personality/vox_personality` turns a character's original lines into a voice personality profile:

```powershell
cd personality
python -m vox_personality all mira          # clip list -> Vox delivery pass -> profile
python -m vox_personality suggest mira "You touched the manifold, didn't you?"
python -m vox_personality plan mira examples/lines.example.json
python -m vox_personality pick scores.json
```

See [personality/README.md](personality/README.md) for the workspace layout, the measurements and the
picking rules. A fictional sample character ships with the app; choose **Characters → Sample character**.

## MCP server

[`integrations/mcp`](integrations/mcp/README.md) exposes twelve tools (`vox_health`, `vox_profiles`,
`vox_take_preview`, `vox_take_render`, `vox_rollback_apply`, ...) over stdio. Every render is previewed first, hash-pinned
and recoverable; there is no network service and no GUI control.

## Reference

## Requirements

- Windows 10/11 x64.
- Visual Studio 2022 (17.x) with the `Desktop development with C++` workload.
  The supplied presets explicitly select its CMake generator.
- CMake 3.27 or newer.
- vcpkg, available through `VCPKG_ROOT`.
- Git.
- Python 3.12 for the CPU tool tests, with dependencies from
  `tests/requirements.txt`. Keep GPU engine packages in separate environments.

The project uses vcpkg manifest mode. The CI workflow pins vcpkg to baseline
`e6ed7c5be05eaedc2d06ee3e51bd059409429c5e`.
CI uses the `windows-2022` runner to match the Visual Studio 2022 presets.
`windows-latest` can select a newer Visual Studio generation that those presets
cannot use. A compiler preflight runs before dependency installation.

### Build and test from source

Clone the repo and set up vcpkg:

```powershell
git clone https://github.com/CrispyW0nton/Vox-Studio.git
cd Vox-Studio

$env:VCPKG_ROOT = 'C:\vcpkg'
if (!(Test-Path "$env:VCPKG_ROOT\.git")) {
  git clone https://github.com/microsoft/vcpkg.git $env:VCPKG_ROOT
}
git -C $env:VCPKG_ROOT fetch origin e6ed7c5be05eaedc2d06ee3e51bd059409429c5e --depth 1
git -C $env:VCPKG_ROOT checkout e6ed7c5be05eaedc2d06ee3e51bd059409429c5e
& "$env:VCPKG_ROOT\bootstrap-vcpkg.bat"
```

From a Visual Studio 2022 developer PowerShell, create a CPU test environment,
then configure, build and test Release:

```powershell
py -3.12 -m venv .venv-tests
& .\.venv-tests\Scripts\python.exe -m pip install -r tests\requirements.txt
cmake --preset windows-msvc-release "-DPython3_EXECUTABLE=$PWD/.venv-tests/Scripts/python.exe"
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release --output-on-failure
```

The first configure can take a long time while vcpkg builds Qt and the other
native dependencies. CTest includes native C++/Qt tests and CPU Python tool
tests; it does not download voice models or verify GPU synthesis and acting
quality. For tool tests without a native build, run:

```powershell
& .\.venv-tests\Scripts\python.exe -B -m unittest discover -s tests/tools -p 'test_*.py'
```

Run the app:

```powershell
& 'C:\_b\voxstudio\r\Release\VoxStudio.exe'
```

Debug builds use the `windows-msvc-debug` preset and output to
`C:\_b\voxstudio\d\Debug\`.

## Local Runtime Data

The current emotion controls, Voice Lab launchers and character-laboratory source
are preserved in this repository. See [machine recovery](docs/RECOVERY.md) for
the source manifest, upstream engine revisions and the private data that must be
backed up separately.

The source snapshot can be verified without loading any engine:

```powershell
& .\.venv-tests\Scripts\python.exe tests/tools/test_character_lab_snapshot.py
```

Restoring those tools requires the sibling `baodur-lab` and `characters`
directories plus the private character configuration and voice data. Configure
`labRoot` and `voicesRoot` in `%LOCALAPPDATA%\VoxStudio\voice_lab.json` as
described in the [recovery guide](docs/RECOVERY.md). The desktop uses that
external laboratory; the checked-in snapshot is its recovery source.

Vox Studio stores user/runtime data under:

```text
%LOCALAPPDATA%\VoxStudio\
```

Important subfolders:

- `logs\` - app logs.
- `secrets\` - DPAPI-protected ElevenLabs API key material.
- `rvc_models\` - user-imported RVC `.pth` and `.index` files.
- `rvc_sidecar\` - installed local RVC sidecar payload.
- `onnxruntime\` - optional `onnxruntime.dll` runtime location.
- `rvc_onnx_models\` - native ONNX RVC model bundles.
- `engines\voxcpm2\` - isolated VoxCPM2 Python/GPU runtime and model cache.
- `engines\seed-vc\` - isolated official Seed-VC runtime for Performance Mirror.
- `performance_mirror_sidecar\` - lightweight local audio bridge and setup tool.
- `voxcpm_profiles\` - local character identity references and profile metadata.
- `voxcpm_training\` - prepared 16 kHz manifests and local LoRA checkpoints.
- `voxcpm_sidecar\` - phrase-live transcription and rendering service.
- `generated_vocal_actions\` - cached character laughs, sighs, and other
  nonverbal performances generated locally for profile use.

Do not commit API keys, voice models, ONNX models, signing keys, or generated
project data. `.gitignore` is set up to keep those out of source control.

## ElevenLabs Setup

The first launch requires each user to enter their own ElevenLabs API key.
Vox Studio does not ship with a shared or developer key. The supplied key is
verified with ElevenLabs before it is saved. It is then stored only on that PC
with Windows DPAPI, encrypted for the current Windows account, and is never
copied into the repository or app bundle.

To replace a saved key later, open **Settings**, enter the new key, click
**Save**, then use **Test Connection**.

Use **Voices** to sync or clone a voice, then select **Assign to Character** to
attach it to a character imported from a script. Vox Studio stores the voice
identity and project assignment locally; ElevenLabs does not make its trained
voice model weights exportable.

In **Live Mic**, use **Mic Check** to verify the selected input and headphone
output with your unchanged microphone. **Performance Mirror** is the default
live character mode: it converts the microphone waveform continuously, so the
selected character follows the performer's timing, pauses, emphasis, energy,
and pitch movement without transcription or phrase regeneration. Character
slots switch the active local model directly. A character-trained RVC checkpoint
is preferred because it holds identity substantially better than a short
zero-shot reference. Characters without a trained checkpoint use Reference
Mirror as a fallback, and the active engine is named beside the selected voice.
**Hear Result** monitors only the converted character; **Live Input**
independently adds the unchanged mic when explicitly enabled.

**HQ Phrase** captures one phrase at a time and plays it after a natural pause.
Local Whisper transcription supplies the words. A smoothed delivery
detector classifies each phrase as calm, measured, neutral, emphatic, urgent,
questioning, reflective, or sarcastic from its language, pace, dynamics,
pauses, and pitch contour. For a trained local character, the selected LoRA
adapter supplies a stable identity while those measurements produce detailed
delivery controls.
Legacy profiles fall back to matching a compatible in-character reference.
Live Mic shows the detected delivery after each HQ phrase. **Hear Result** is
armed automatically and plays the character phrase through the selected
headphones.

Carth adds a character-specific palette derived from his game dialogue: dry
wry skepticism, guarded distrust, contained vulnerability, understated warmth,
moral disapproval, and protective resolve. These refine his manner without
replacing phrase-level pace, pitch, pauses, or intensity.

Live transcription uses Whisper Turbo on supported GPUs and supplies a local
KOTOR vocabulary for character, place, and ship names. If Turbo cannot load,
Vox Studio falls back to the smaller cached English recognizer. Entering the
script line remains the most accurate option because it bypasses transcription.

Typing the line is optional. When present, it bypasses transcription for exact
script wording. Saved results appear immediately under **Recent Takes**, where
they can be played, starred, revealed in Explorer, or deleted. **Broadcast**
sends the same character result to a selected virtual audio line for OBS, games,
or chat software.

Use **Monologue** for an uninterrupted long-form performance. Vox Studio keeps
recording while you speak, divides the performance only at natural pauses,
renders every section after you stop, and then plays the complete character
result. An optional exact script is allocated across those sections at sentence
boundaries. Choose a capture name and folder before recording; the finished
changed-voice performance is saved there as MP3 and can be opened directly with
**Open in Explorer**. When take saving is enabled, it is also stored in the
project.

The **Generated Takes** list supports multi-selection. Click individual takes or
use **Select All**, then choose **Export as .mp3** and select a folder.

The **Text to Speech** workspace generates typed dialogue with the same local
VoxCPM2 character profiles. Long scripts are split and stitched at sentence
boundaries. Select one delivery tag from Natural, Calm, Measured, Reflective,
Warm, Wry, Guarded, Wounded, Resolute, Urgent, Questioning, or Sarcastic.
Generated speech plays through the selected output and is saved under
**Generated Takes** for replay, starring, Explorer access, or deletion.
Vocal stage directions wrapped in asterisks are rendered as in-character
nonverbal beats instead of spoken labels. Examples include `*sighs*`,
`*laughs*`, `*gasps*`, `*coughs*`, `*groans*`, `*sobs*`, and `*dies*`.
Normal emphasis such as `*very*` remains spoken dialogue.

Vocal reactions use a separate performance bank rather than asking the speech
model to pronounce an action. Clean licensed reaction clips are used directly
for effort, pain, gasps, screams, and death sounds. Missing reactions can be
generated offline with Dia from a character profile, reviewed once, and cached;
they are never generated in the middle of playback. Direct cached audio is
preferred over prompt-based fallbacks so a weak synthetic sigh cannot replace a
verified performance.

Choose **Storytelling** for monologues and narrative scenes. Vox Studio analyzes
the pasted text as changing thought beats, preserves the exact wording, and
directs the hook, setup, escalation, turns, climax, and ending independently.
**Preview Flow** shows the planned intent, emotional color, and operative words
before synthesis. The renderer keeps one stable character identity across the
story while varying pacing, emphasis, energy, and pauses only when the thought
or dramatic situation changes.

VoxCPM2 HQ Phrase mode is phrase-live rather than waveform conversion: the
result begins after a natural pause and local inference delay. The model remains
loaded between phrases. Use **Performance Mirror** for live acting and
**Imported RVC** for existing `.pth`/`.index` models.

## Performance Mirror

Performance Mirror is the user-facing live mode. For a character with an
installed trained checkpoint, Vox Studio routes 240 ms microphone blocks through
the official RVC real-time pipeline. This changes speaker identity while
retaining the performed timing and pitch contour. Shared speech and pitch
components stay loaded when character slots change. Low-level room noise is
gated before playback, and converted audio can be sent simultaneously to
headphones, a selected virtual microphone, and a saved MP3 project take.

When no trained character model is installed, Reference Mirror listens on
`http://127.0.0.1:18910` and runs the official
[Seed-VC](https://github.com/Plachtaa/seed-vc) real-time tiny model in a separate
local process. It uses 360 ms blocks and a profile reference. Use **Install
Mirror Engine** once on a new PC to enable that fallback. The setup creates an
isolated CUDA environment under `%LOCALAPPDATA%\VoxStudio\engines\seed-vc\`.
Vox Studio does not redistribute upstream source, model weights, or character
recordings.

For a command-line setup:

```powershell
powershell -ExecutionPolicy Bypass -File `
  third_party\performance_mirror_sidecar\setup_performance_mirror.ps1
```

Run a file through the same streaming endpoint:

```powershell
& "$env:LOCALAPPDATA\VoxStudio\engines\seed-vc\.venv\Scripts\python.exe" `
  tools\smoke_performance_mirror.py --source input.wav `
  --voice-id YOUR_VOICE_ID --output mirror-test.wav
```

## VoxCPM2 Profiles

The local service listens on `http://127.0.0.1:18990`. Each profile lives under:

```text
%LOCALAPPDATA%\VoxStudio\voxcpm_profiles\<voice_id>\
```

`reference.wav` contains one clean identity reference for trained characters.
The optional `lora\` folder contains the character adapter, `styles\` contains
fallback delivery anchors, and `profile.json` records source coverage and
inference settings.

Prepare exact Carth or Bao-Dur dialogue/audio pairs from an installed game:

```powershell
& "$env:LOCALAPPDATA\VoxStudio\engines\voxcpm2\.venv\Scripts\python.exe" `
  tools\prepare_kotor_character_corpus.py `
  --game-root "C:\Program Files (x86)\Steam\steamapps\common\swkotor" `
  --character Carth --voiceover-token cart `
  --output "$HOME\Documents\KotorMods\Voices\RvcDatasets\CarthExact"

& "$env:LOCALAPPDATA\VoxStudio\engines\voxcpm2\.venv\Scripts\python.exe" `
  tools\prepare_voxcpm_finetune.py --voice carth
```

The generated manifest and training config stay under
`%LOCALAPPDATA%\VoxStudio\voxcpm_training\`. Run the official VoxCPM2 trainer
from a local VoxCPM 2.0.3 source checkout:

```powershell
$voxCpmSource = "$env:LOCALAPPDATA\VoxStudio\engines\voxcpm2\source-2.0.3"
& "$env:LOCALAPPDATA\VoxStudio\engines\voxcpm2\.venv\Scripts\python.exe" `
  "$voxCpmSource\scripts\train_voxcpm_finetune.py" `
  --config_path "$env:LOCALAPPDATA\VoxStudio\voxcpm_training\carth\train_lora.yaml"
```

Then rebuild the profiles:

```powershell
& "$env:LOCALAPPDATA\VoxStudio\engines\voxcpm2\.venv\Scripts\python.exe" `
  tools\prepare_voxcpm_profiles.py
```

To prepare local character-specific laughs, sighs, and chuckles, install the
isolated Dia action runtime and generate a reviewable cache before rebuilding:

```powershell
powershell -ExecutionPolicy Bypass -File tools\install_dia_actions.ps1

& "$env:LOCALAPPDATA\VoxStudio\engines\dia-actions\.venv\Scripts\python.exe" `
  tools\prepare_paralinguistic_actions.py `
  --voice-id YOUR_VOICE_ID `
  --action sigh --action laugh --action chuckle --variants 2
```

Dia and VoxCPM2 are used from their upstream projects and downloaded into local
runtime folders. Generated reaction WAVs, licensed source recordings, manifests,
and character adapters remain local and are not distributed by Vox Studio.

Pass `--voice "Carth"` or `--voice "Bao-Dur"` to rebuild one profile. The
builder installs a completed local adapter only when its training summary
identifies the profile's current corpus. This prevents an older mixed or
superseded dataset from silently changing the character voice.
Licensed game audio, prepared manifests, and adapter weights remain local and
are never included in the repository.

`third_party\voxcpm_sidecar\pronunciations.json` contains local synthesis-only
respellings for character and place names such as Carth, Atton, Bao-Dur, Kreia,
Telos, Rodian, Nar Shaddaa, Pazaak, Sabacc, and Gamorreans. The saved script and
take transcript keep their original spelling.

The source tree contains the service and profile tooling, not model weights or
licensed voice audio. Those remain local user data.

On a new Windows machine, install the isolated GPU runtime and model cache once:

```powershell
powershell -ExecutionPolicy Bypass -File tools\install_voxcpm_runtime.ps1
```

## RVC Status

There are two ways RVC is selected in the UI:

- **Performance Mirror** automatically selects the trained model assigned to
  the current character.
- **Imported RVC** lets the performer select an installed model directly.

Both use the **Sidecar** runtime by default. It starts the Vox Studio real-time
bridge on `http://127.0.0.1:18888`, talks to `/health` and `/convert_chunk`, and
runs imported `.pth` plus `.index` models through the official RVC real-time
pipeline. Audio is processed in stateful 240 ms blocks with RMVPE pitch
extraction and SOLA crossfading.

The optional **Native ONNX** runtime loads `onnxruntime.dll` dynamically and
expects model bundles under
`%LOCALAPPDATA%\VoxStudio\rvc_onnx_models\<model_id>\`.

The sidecar expects the official RVC runtime under
`%LOCALAPPDATA%\VoxStudio\training\RVC-WebUI\`. Model weights and indexes remain
user-owned runtime artifacts under `%LOCALAPPDATA%\VoxStudio\rvc_models\`; they
are not committed to this repository. ONNX Runtime DLLs and `.onnx` graphs are
also external runtime artifacts.

To train and install a character checkpoint from the locally selected,
licensed dialogue recorded in an existing VoxCPM profile:

```powershell
& "$env:LOCALAPPDATA\VoxStudio\training\RVC-WebUI\.venv\Scripts\python.exe" `
  tools\train_character_rvc.py `
  --voice-id <voice-id> `
  --experiment <training-name> `
  --model-id <model-id> `
  --display-name <display-name>
```

The tool runs preprocessing, RMVPE and HuBERT extraction, RVC v2 training, and
index generation directly. It then writes a model manifest with the matching
character voice ID, allowing Performance Mirror to discover it automatically.

The older compatibility sidecar source remains under
`tools/rvc_compat_sidecar/` for protocol-only tests. It passes audio through and
must not be used for character conversion.

More detail is in [docs/RVC_NATIVE.md](docs/RVC_NATIVE.md).

## Project Layout

```text
cmake/                 CMake helpers for Qt, warnings, and packaging
docs/                  Voice Lab, audition, recovery, architecture and RVC docs
installer/             Inno Setup snippets
integrations/mcp/      local MCP server for Claude, Codex and other MCP clients
models/                model release manifest and licence texts
personality/           personality engine (profiles, recipes, layering, take picking)
resources/             generated artwork (prompts in resources/art/PROMPTS.md) and the Windows icon
src/app/               app entry point and logging
src/audio/             miniaudio, files, preview, capture, buffers, resampling
src/core/              domain models and rendering/take logic
src/db/                SQLite repositories and migrations
src/io/scripts/        script importers
src/net/elevenlabs/    ElevenLabs REST/TTS/STS/voices clients
src/performance_mirror/ local Seed-VC sidecar process management
src/platform/win/      Windows app paths and single-instance guard
src/rvc/               sidecar, model registry, native ONNX RVC plumbing
src/secrets/           DPAPI secret storage
src/ui/                Qt widgets, theme, Home and Characters pages
src/voxcpm/            VoxCPM2 service process and HTTP client
tests/                 Catch2, Qt, fixture, and tool tests
third_party/           sidecar sources and metadata, no heavyweight payloads
tools/                 Voice Lab, audition, narration, corpus, RVC and model tools
tools/character_lab/   manifest-verified character-laboratory sources
```

## Useful Commands

Run all Release tests:

```powershell
ctest --preset windows-msvc-release --output-on-failure
```

Run the native RVC smoke tool help:

```powershell
& 'C:\_b\voxstudio\r\Release\VoxStudioRvcNativeSmoke.exe' --help
```

Inspect a set of ONNX model contracts:

```powershell
python tools\scripts\inspect_onnx_contract.py `
  --generator C:\models\hero\generator.onnx `
  --hubert C:\models\hero\hubert.onnx `
  --f0 C:\models\hero\rmvpe.onnx `
  --out C:\models\hero\graph_contract.json
```

Build a clean RVC dataset from KOTOR dialogue:

```powershell
python tools\scripts\build_kotor_rvc_dataset.py `
  --source-root 'C:\Games\swkotor\streamwaves' `
  --selection-dir 'C:\VoiceSelections\Carth' `
  --output-dir 'C:\RvcDatasets\CarthConversational' `
  --exclude-name-glob 'nm01aacart*.wav' `
  --exclude-name-glob 'n_m1bncart*.wav'
```

KOTOR can store MP3 dialogue behind a misleading WAV header. The dataset tool
detects and removes the game wrapper before decoding, writes mono PCM training
audio, rejects noise-like output, and records a manifest beside the dataset.
The exclusion globs above omit Carth's Endar Spire communicator lines so the
model learns his conversational recording rather than the in-game radio effect.

## Development Notes

- Keep audio callbacks lock-free and avoid UI-thread blocking.
- Prefer focused tests around repositories, importers, network parsing, RVC
  contracts, and Qt panels.
- Keep LGPL dependencies dynamically linked.
- Large runtime payloads belong in installer/runtime delivery, not git.
- See [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md) for the pass-based
  roadmap.

## License

Project license is not finalized yet. Third-party notices live with their
respective vendored metadata where present, and release packaging must include
the required notices for dynamically linked LGPL components.
