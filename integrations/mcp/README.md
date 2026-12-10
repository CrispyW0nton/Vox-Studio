# Vox Studio MCP server

A local [Model Context Protocol](https://modelcontextprotocol.io) server that lets Claude, Codex or any MCP client
render Vox Studio character takes. It calls the app's own VoxCPM sidecar (`render_text` and the profile loader) in
an owned local process. There is no HTTP port, no cloud voice service and no GUI control; arbitrary paths,
executables and endpoints are never accepted.

## Tools

`vox_health`, `vox_capabilities`, `vox_profiles`, `vox_profile_get`, `vox_reference_get`, `vox_profile_preview`,
`vox_profile_create`, `vox_take_preview`, `vox_take_render`, `vox_operation_get`, `vox_rollback_preview`,
`vox_rollback_apply`.

- A take is previewed first; the render must quote the preview's `expectedRevision`, a unique `operationId` and
  `intent: "apply"`. Failed or uncertain operations are never re-rendered automatically.
- Text is limited to 2,000 characters per take, with the twelve native deliveries and `standard` or
  `storytelling` mode. Opt-in `short-paragraph` and `continuous-monologue` segmentation keep long reads stable.
- Character profiles with a trained LoRA adapter (safetensors only) render on the non-compiling offline runtime;
  `*stage direction*` cues use the profile's vocal-action clips. Pass `mp3: true` for an MP3 beside the WAV.
- New profiles must start with `mcp_` and need a consented reference (`own-voice`, `licensed-voice` or
  `original-synthetic`).

## Setup

```powershell
cd integrations/mcp
npm install
node qualify.mjs        # pins this machine's runtime: writes runtime-lock.json and catalog.json
node client.mjs catalog
```

`qualify.mjs` hashes the sidecar, the VoxCPM package, the Python interpreter and the model snapshot. Every later
operation refuses to run if any of them drift; run it again after an update.

Register the server with your client, for example in Claude Code:

```powershell
claude mcp add vox-studio -- node C:/path/to/Vox-Studio/integrations/mcp/server.mjs
```

| Variable | Default | Meaning |
|---|---|---|
| `VOX_STUDIO_ROOT` | this repository | where `third_party/voxcpm_sidecar` lives |
| `VOX_MCP_STATE` | `%LOCALAPPDATA%\VoxStudio\mcp-v1` | references, operations, payloads and archives |

The VoxCPM runtime and profiles are the app's own: `%LOCALAPPDATA%\VoxStudio\engines\voxcpm2` and
`%LOCALAPPDATA%\VoxStudio\voxcpm_profiles`.

## State

- `references/<referenceId>.wav`: a manually staged, permitted source reference.
- `operations/<operationId>/inputs/`: the immutable profile snapshot used for the take.
- `operations/<operationId>/payload/take.wav`: the 48 kHz mono master (plus `take.mp3` when asked).
- `operations/<operationId>/archive/`: the retained output after a rollback.

A Windows mutex serialises modifying operations, and an owned Windows Job ends native work if the server exits.
Every take still needs a listening, identity, pronunciation and timing review.
