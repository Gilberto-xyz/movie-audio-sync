# Movie Audio Sync

Codex plugin and standalone Python script for syncing an external dub to a target movie by aligning audio references and remuxing the prepared track with `ffmpeg`.

## What It Does

- works on audio-only references during analysis
- aligns a common-language source track to a common-language target track
- composes that transform onto the dub track
- preserves the target video stream and remuxes only once at the end
- can preserve the original dub codec in `--audio-codec auto` when local `ffmpeg` supports it

## Requirements

- Python 3.11+
- `ffmpeg`
- `ffprobe`
- Python dependency: `numpy`

Install the Python dependency with:

```powershell
pip install -r requirements.txt
```

## Install As A Codex Plugin

1. Clone this repo into your local plugins folder:

```powershell
git clone https://github.com/Gilberto-xyz/movie-audio-sync.git "$HOME/plugins/movie-audio-sync"
```

2. Add or update `~/.agents/plugins/marketplace.json` so it includes:

```json
{
  "name": "movie-audio-sync",
  "source": {
    "source": "local",
    "path": "./plugins/movie-audio-sync"
  },
  "policy": {
    "installation": "AVAILABLE",
    "authentication": "ON_INSTALL"
  },
  "category": "Media"
}
```

3. Restart Codex or reload plugins.

## Run As A Script

Show the available arguments:

```powershell
python .\scripts\sync_audio.py --help
```

## Core Inputs

- target movie file: `--video`
- source media or audio file: `--audio`
- target reference track: `--target-audio-stream`
- source reference track: `--analysis-source-audio-stream`
- source dub track: `--source-audio-stream`

If the source file is audio-only, the dub track also serves as the reference track.

## Example

```powershell
python .\scripts\sync_audio.py `
  --video "C:\media\target-4k.mkv" `
  --audio "C:\media\source-1080.mkv" `
  --output "C:\media\target-4k.synced.mkv" `
  --target-audio-stream "0:a:0" `
  --analysis-source-audio-stream "0:a:1" `
  --source-audio-stream "0:a:0" `
  --audio-language spa `
  --audio-title "Espanol Latino Sincronizado" `
  --overwrite
```

## Output Choices

- Default behavior is `--audio-codec auto`.
- In `auto`, the script preserves the source dub codec when local `ffmpeg` can encode it and also preserves the source dub bitrate when `ffprobe` exposes it.
- `dts`, `truehd`, and `mlp` are preserved too when the local encoder exists; the script adds `-strict -2` automatically for those experimental encoders.
- If the source dub codec is not available as a local encoder, the script falls back to lossless PCM instead of forcing `flac`.
- You can still force `--audio-codec ac3`, `--audio-codec flac`, `--audio-codec aac`, or another `ffmpeg` encoder when needed.

## Notes

- The script keeps the target video as `copy`.
- The prepared dub can also be exported separately with `--prepared-audio-output`.
- Use `--dry-run` to print the derived mapping and `ffmpeg` commands without writing files.
