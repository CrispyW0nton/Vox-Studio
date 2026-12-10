# Contributing

Thanks for helping. Issues and pull requests are welcome.

- Build and test with the steps in the README (Reference -> Build and test from source). CI must pass.
- Keep audio callbacks lock-free and the UI thread free of blocking work. Follow `docs/CODING_STANDARDS.md`.
- Never commit API keys, voice recordings, trained voice models or other people's voice data. Examples and tests
  use fictional characters only. Run `./tools/check_no_secrets.ps1` before pushing.
- Character data belongs in your private directory (`%LOCALAPPDATA%\VoxStudio\private`), not in the repository.

## Licence of contributions

By submitting a contribution you confirm that you wrote it (or have the right to submit it) and agree that it is
licensed under GPL-3.0-or-later and that the copyright holder may also distribute it in commercially licensed
editions of Vox Studio (see [LICENSING.md](LICENSING.md)).
