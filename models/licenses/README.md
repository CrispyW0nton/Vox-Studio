# Model licences

The `models-v1` release redistributes third-party pretrained models unchanged, under their own licences.
Each upstream model card is the authority; the texts here are copies for convenience.

| Model | Licence | Upstream |
|---|---|---|
| VoxCPM2 | Apache-2.0 (`Apache-2.0.txt`) | https://huggingface.co/openbmb/VoxCPM2 |
| Dia 1.6B (0626) | Apache-2.0 (`Apache-2.0.txt`) | https://huggingface.co/nari-labs/Dia-1.6B-0626 |
| Qwen3-TTS 12Hz 1.7B Base | Apache-2.0 (`Apache-2.0.txt`) | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base |
| Chatterbox | MIT (`MIT-chatterbox.txt`) | https://huggingface.co/ResembleAI/chatterbox |
| faster-whisper base.en, large-v3-turbo | MIT (`MIT-faster-whisper.txt`) | https://huggingface.co/Systran/faster-whisper-base.en, https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo |
| RVC HuBERT base, RMVPE, pretrained v2 | MIT (`MIT-rvc.txt`) | https://huggingface.co/lj1995/VoiceConversionWebUI |

Models whose licences do not allow redistribution (IndexTTS-2.5, emotion2vec+, WavLM SV) or that install with
their own engine (Seed-VC, GPL-3.0; UTMOSv2) are listed in `models/manifest.json` under `not_packaged` and in the
README; install them from upstream. Voices you clone or train belong to you and the people you recorded, and are
never part of this repository or its releases.
