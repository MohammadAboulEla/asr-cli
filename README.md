# asr-cli

Pluggable local Arabic/multilingual Speech Recognition (ASR) CLI and OpenAI-compatible HTTP/WebSocket server.

## Quick Start

```powershell
# Check GPU / CUDA / Mic
uv run asr info

# List microphones
uv run asr mics

# List configured models and cache status
uv run asr models

# Record from mic (press Enter to stop) and transcribe
uv run asr record

# Capture system audio (e.g. YouTube/speakers) via Windows WASAPI loopback
uv run asr record --loopback

# Live YouTube transcription + English translation saved to Markdown
uv run asr dictate --live --loopback -t en -o output/youtube_notes.md

# Paragraph-by-paragraph dictation (Enter = save, r = redo last, q = quit)
# Overwrites output file by default; pass -a / --append to append
uv run asr dictate -o output/draft.md

# Live streaming dictation (updates every 1.5s while speaking)
uv run asr dictate --live -o output/draft.md

# Transcribe an existing audio file
uv run asr transcribe sample.wav

# Compare multiple models on the same recording
uv run asr bench sample.wav -m cohere-nano,cohere-arabic
```

## Translation (Free, No API Key)

Add `-t / --translate <lang>` to `transcribe`, `record`, or `dictate` to translate the transcript after recognition (no API key needed):

- `-t / --translate <lang>`: Outputs **only** the translated text by default.
- `--bilingual`: Outputs **both** original and translated text. In `dictate -o`, both are saved as one paragraph so `r` (redo) removes both cleanly.
- `--translator <provider>`: `auto` (default, tries `google` -> `microsoft` -> `bing`), or explicitly `google`, `microsoft`, or `bing`.
- In `dictate --live`, live previews stay in the source language to avoid rate limits and lag; translation runs once when you press `Enter` to commit a paragraph.

```powershell
# Transcribe an Arabic file and output English only
uv run asr transcribe sample.wav -t en

# Record from mic and print both original Arabic and English
uv run asr record -t en --bilingual

# Live dictation saving translated English paragraphs to Markdown
uv run asr dictate --live -t en -o output/draft.md

# Benchmark free translation providers (cold & warm latency)
uv run asr test-translate
```

## Managing Models

```powershell
# Switch default model
uv run asr use cohere-arabic

# Download weights into local Hugging Face cache without recording
uv run asr pull cohere-arabic

# Add a new model alias to models.json (backend auto-detected if omitted)
uv run asr add my-model org/model-name --language ar --desc "Custom Arabic ASR"

# Remove a model alias from models.json
uv run asr remove my-model
```

Supported backends: `cohere`, `hf` (`transformers` pipeline), `faster-whisper` (`uv sync --extra whisper`), `tinyasr` (`uv sync --extra tinyasr`).
You can also pass any Hugging Face repo ID ad-hoc with `-m org/model-name`.

## HTTP & WebSocket Server

Keep a model warm in VRAM for external apps (e.g. Memo):

```powershell
# Preload default model and keep it warm (or auto-unload after 10 idle minutes)
uv run asr serve --port 8787 --preload cohere-nano --idle-unload 10
```

### Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Basic liveness check (`default_model`, `loaded_model`) |
| `GET` | `/v1/status` | Loaded model, CUDA VRAM allocated/reserved (MB), idle seconds, active requests |
| `GET` | `/v1/models` | OpenAI-compatible list of configured models |
| `POST` | `/v1/models/load` | Load/switch model into VRAM (`{"model": "cohere-nano"}`; omit for default) |
| `POST` | `/v1/models/unload` | Unload active model and free VRAM |
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible multipart transcription (`file`, `model`, `language`, `response_format`, optional `translate_to`, `translator`) |
| `POST` | `/v1/audio/translations` | OpenAI-compatible audio translation (`target_language` default `en`, `translator` default `auto`) |
| `WS` | `/v1/audio/stream` | Live streaming: send 16kHz mono PCM16 bytes + `{"type":"commit"}`/`{"type":"reset"}`; optional `translate_to`, `translator` query params (translates on `commit`) |
| `POST` | `/v1/shutdown` | Gracefully stop the server |
