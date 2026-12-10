# Desktop Voice Lab

The **Voice Lab** tab in Vox Studio discovers the local engine installations,
character labs, trained checkpoints, desktop profiles and RVC models. Selecting
a character exposes its source decisions, performance bible, takes, mastering
files and listening pack. The desktop references the files at their existing
locations.

The inventory refreshes when first opened. **Refresh inventory** picks up new
checkpoints and profiles. “Present” means files exist; it does not certify an
engine, a voice or a performance.

## Render workflows

Choose a recipe, choose its JSON script, optionally select comma-separated line
IDs and 1–6 seeds, then **Preview render**. VoxCPM recipes also expose the chosen
LoRA checkpoint. A successful preview unlocks **Render preview**. The workers use
the existing lab's provenance, speaker-screening and held-out-reference checks.
Editing inputs or changing referenced files requires another preview.

Supported desktop launchers:

- VoxCPM2 lab synthesis with original audio, selected LoRA and character recipe.
- GPT-SoVITS with a configured character's selected checkpoint and references.
- IndexTTS 2.5: original-reference performance auditions for configured characters.
- Qwen3-TTS and Chatterbox: import an existing `narration_audition.py` recipe.
  The imported recipe retains its reference hash, model snapshot, texts, seeds,
  Qwen options and Chatterbox watermarking. Its outputs stay in `VoiceAuditionV1`.
- IndexTTS-2.5 direct auditions: import an `indextts25` recipe to keep a fixed
  authorized voice reference while supplying bounded emotion vectors per phrase.
  This uses the installed external engine, not a configured character's corpus.
  Source/model/terms hashes, output claims and all admission limits remain in
  effect. The model has its own Bilibili terms; see [audition details](NARRATION_AUDITIONS.md).

New lab jobs and receipts live in `%LOCALAPPDATA%/VoxStudio/desktop_jobs/`.
The worker writes raw and trimmed auditions. Review the selected take with the
linked mastering and listening files before producing a final export.

The inventory also lists RVC, live Seed-VC Performance Mirror, Dia reactions,
lip-sync, music and evaluation runtimes. Use those through Live Mic or their
dedicated local tools.

## Audition, pick and master

Start with an authorized corpus, a personality profile and a fixed identity
reference. Audition the reference alone and, if available, a LoRA checkpoint
trained from the same corpus. Save the checkpoint, CFG, reference, instruction
and seed with each take. Compare `idref_instr` (identity reference and
instruction) and `ref_prompt` (reference prompt) where the recipe supports them.
Screen for wording, voice identity and delivery across several lines before
choosing a recipe.

For Sela Quorin, for example, audition a quiet statement and a question with
the same reference. Listen for a consistent low contralto and an ending that
suits each line. Keep the raw take and receipt when you trim and master the
chosen reading. Approve the mastered export by ear in the intended mix.
Audition recipes are separate from the profiles used by TTS and Live Mic.

## Local paths and resource handling

Runtime discovery uses `%LOCALAPPDATA%/VoxStudio`. Set `labRoot` and
`voicesRoot` in `%LOCALAPPDATA%/VoxStudio/voice_lab.json` to point to the
external worker installation and your private voice data.

Render admits one non-display GPU by UUID with at least 18,000 MiB free, keeps
4 GiB free on every display GPU, and requires 10 GiB physical RAM and 17 GiB
commit free before loading. The worker's stricter existing checks also apply.
These limits apply to desktop audition jobs. The exclusive
`<voicesRoot>/gpu_train.lock` stays with the session that owns it. A 3 GiB
host-memory floor stops only the owned worker. **Stop** preserves partial
output. Create a new job after reviewing it.

## Build and validation

The `VoxStudioVoiceLabBundle` target refreshes the Python bridge, narration
worker and IndexTTS adapter on every build, including builds with no C++ changes. Models remain local.
The desktop shortcut targets `C:/_b/voxstudio/r/Release/VoxStudio.exe`.

Run `ctest --preset windows-msvc-release --output-on-failure`. The suite includes
native Voice Lab UI tests and bridge tests for changed references, invalid inputs,
single-use jobs, shared locks and resource admission. Actual engine dry runs are
separate from GPU synthesis or human listening acceptance.

### Consolidation verification on October 9, 2026

- Release build succeeded; the existing desktop shortcut targets that executable.
- All 18 CTest suites passed, including the 10 new bridge contract tests.
- All 11 narration audition tests passed.
- Native Qt verification passed all five checks with the local inventory,
  including a preview launched from the panel with a saved receipt.
- Worker previews passed for VoxCPM2, GPT-SoVITS, IndexTTS, Qwen and Chatterbox.
- Bundled bridge and narration worker hashes match their current source files.

Local evidence: `build/desktop-consolidation-ctest.log`,
`build/desktop-narration-tests.log`, `build/voice-lab-qt-visual.txt`,
`build/desktop-voice-lab.bmp`, and `build/desktop-previews/`.
This update did not run GPU synthesis, train models, master audio or install
game dialogue. The external Computer Use launcher failed; native UI validation
was performed with the Qt test harness.
