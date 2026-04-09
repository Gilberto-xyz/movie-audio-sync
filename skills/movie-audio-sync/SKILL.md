---
name: movie-audio-sync
description: Sync an external dub by aligning a common-language reference track against the target movie, then applying that transform to the dub and remuxing it with ffmpeg.
---

# Movie Audio Sync

Use this plugin when a user has a target movie, a source media file or audio file, a dub track to transfer, and ideally one audio track in common between source and target.

## Workflow

1. Identify the target reference track.
Usually the original language track from the target movie.

2. Identify the source dub track.
This is the track that will be rendered and muxed.

3. If the source media also has a common-language track, pass it as `--analysis-source-audio-stream`.
This is the most reliable path.

4. Let the script analyze strong scenes on the audio-only references.
It fits a target-reference to source-reference mapping, then composes that with the source-reference to source-dub mapping when needed.

5. Render the prepared dub first and remux only once at the end.

## Recommended Command

```powershell
python ../../scripts/sync_audio.py `
  --video "C:\path\target-4k.mkv" `
  --audio "C:\path\source-1080.mkv" `
  --output "C:\path\target-4k.synced.mkv" `
  --target-audio-stream "0:a:0" `
  --analysis-source-audio-stream "0:a:1" `
  --source-audio-stream "0:a:0" `
  --audio-language spa `
  --audio-title "Espanol Latino Sincronizado" `
  --default-track `
  --dry-run
```

## Guidance

- `--target-audio-stream` is the target-side alignment reference.
- `--analysis-source-audio-stream` is the source-side alignment reference.
- `--source-audio-stream` is the dub track that actually gets transformed.
- If the source file is audio-only, omit `--analysis-source-audio-stream`.
- By default, `--audio-codec auto` preserves the source dub codec and bitrate when possible.
- `dts`, `truehd`, and `mlp` are preserved too when the local ffmpeg encoder exists; the script adds `-strict -2` automatically for those experimental encoders.
- If the source dub codec is not available as a local encoder, the script falls back to lossless PCM instead of forcing `flac`.
- Only force `--audio-codec ac3`, `--audio-codec flac`, or another codec when the user explicitly asks for it.
- Keep `--mode add` unless the user explicitly wants to replace existing audio tracks.
- Use `--prepared-audio-output` when the user also wants the aligned audio exported separately.
- Use `--dry-run` to inspect the derived mapping before writing files.

## Guardrails

- Do not overwrite the source movie in place.
- Keep the heavy video untouched until the final remux.
- Prefer common-language reference tracks over direct dub-to-target matching whenever possible.
