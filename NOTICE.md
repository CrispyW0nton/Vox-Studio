# Third-party notices

Vox Studio is licensed under GPL-3.0-or-later (see [LICENSING.md](LICENSING.md)). It uses the following third-party
components, each under its own licence. Native libraries are installed by vcpkg and shipped as separate DLLs next to
`VoxStudio.exe`.

| Component | Licence | Notes |
|---|---|---|
| [Qt 6](https://www.qt.io) (Core, Gui, Widgets, Network, Concurrent) | LGPL-3.0 | Dynamically linked. You may replace the Qt DLLs in the install folder with your own build of the same Qt version; Qt sources are available from https://download.qt.io. |
| [OpenSSL 3](https://www.openssl.org) | Apache-2.0 | TLS for Qt Network and curl |
| [SQLite](https://sqlite.org) | Public domain | Project database |
| [SQLiteCpp](https://github.com/SRombauts/SQLiteCpp) | MIT | |
| [curl](https://curl.se) | curl licence (MIT style) | HTTP client |
| [cpr](https://github.com/libcpr/cpr) | MIT | |
| [IXWebSocket](https://github.com/machinezone/IXWebSocket) | BSD-3-Clause | |
| [nlohmann/json](https://github.com/nlohmann/json) | MIT | |
| [spdlog](https://github.com/gabime/spdlog) and [fmt](https://github.com/fmtlib/fmt) | MIT | Logging |
| [miniaudio](https://miniaud.io) | Public domain or MIT-0 | Audio I/O |
| [libsndfile](https://libsndfile.github.io/libsndfile/) | LGPL-2.1-or-later | Dynamically linked |
| [soxr](https://sourceforge.net/projects/soxr/) | LGPL-2.1-or-later | Dynamically linked |
| [Opus](https://opus-codec.org) | BSD-3-Clause | |
| [zlib](https://zlib.net), [Brotli](https://github.com/google/brotli) | zlib, MIT | Compression (curl) |
| [ONNX Runtime](https://onnxruntime.ai) headers | MIT | `third_party/onnxruntime` |
| [Catch2](https://github.com/catchorg/Catch2) | BSL-1.0 | Tests only, not shipped |

## Installed separately

These are downloaded on the user's machine by Vox Studio's setup scripts, run as separate processes and are not
part of this repository or its installer:

- Python engine runtimes (PyTorch, VoxCPM, faster-whisper and their dependencies), each under its own licence.
- [Seed-VC](https://github.com/Plachtaa/seed-vc) (GPL-3.0) for Performance Mirror.
- Optional engines whose model licences forbid redistribution (IndexTTS-2.5, emotion2vec+, WavLM SV).

## Pretrained models

The `models-v1` release redistributes pretrained models unchanged under Apache-2.0 or MIT. Licence texts and
upstream links are in [models/licenses](models/licenses); hashes are in [models/manifest.json](models/manifest.json).
