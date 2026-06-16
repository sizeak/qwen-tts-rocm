# Qwen3-TTS on ROCm

Self-hosted [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) text-to-speech running on
**AMD GPUs via ROCm**, in a container, behind a small HTTP service. It exposes both a
native API and an **OpenAI-compatible** `/v1/audio/speech` endpoint, plus an optional
Gradio UI for auditioning voices.

High-quality multi-speaker TTS in 11 languages, with optional per-request *instruct*
delivery control (tone/emotion/pace). No cloud, no API keys.

## Requirements

- AMD GPU with ROCm support and the `amdgpu` driver loaded (`/dev/kfd` + `/dev/dri` present).
  - Officially supported cards (e.g. RX 7900 / gfx1100) work out of the box.
  - Unsupported GPUs (e.g. the Radeon 780M / gfx1103 iGPU) also work, with one extra
    step — see [Unsupported GPUs](#unsupported-gpus).
- Docker + the Compose plugin. (No ROCm install needed on the host beyond the driver —
  the container ships its own.)
- ~5 GB disk for the model weights.

### Unsupported GPUs

GPUs not on ROCm's official list (e.g. the Radeon 780M / gfx1103) need an
`HSA_OVERRIDE_GFX_VERSION` to masquerade as a supported arch. This is **machine-local**
and deliberately not shipped — create a gitignored `docker-compose.override.yml` (Compose
merges it automatically):

```yaml
services:
  qwen-tts:
    environment: { HSA_OVERRIDE_GFX_VERSION: "11.0.0" }
  demo:
    environment: { HSA_OVERRIDE_GFX_VERSION: "11.0.0" }
```

`11.0.0` (gfx1100) works for the 780M. Supported cards need none of this.

## Getting started

```bash
# 1. Record your GPU's device-node group IDs into .env (one-time, per host)
echo "RENDER_GID=$(getent group render | cut -d: -f3)"  > .env
echo "VIDEO_GID=$(getent group video | cut -d: -f3)"    >> .env

# 2. Download the model weights once (network on, no server yet)
docker compose --profile download run --rm download

# 3. Start the service on http://127.0.0.1:8001
docker compose up --build -d

# 4. Check it's healthy and on the GPU
curl -s http://127.0.0.1:8001/health
```

> The bundled `.env` targets officially-supported GPUs. On an unsupported GPU like the
> Radeon 780M, do the one extra step in [Unsupported GPUs](#unsupported-gpus) first.

Quick test:

```bash
./smoke-test.sh        # exercises /health, /voices and a couple of voices
```

## Choosing a voice

Nine preset speakers: **serena, vivian, uncle_fu, ryan, aiden, ono_anna, sohee, eric, dylan**.
Languages: auto, chinese, english, german, italian, portuguese, spanish, japanese, korean,
french, russian. List them live from the service:

```bash
curl -s http://127.0.0.1:8001/voices
```

Set the **default** voice/language for the service in `.env` (used when a request omits one):

```ini
QWEN_TTS_VOICE=ryan
QWEN_TTS_LANGUAGE=english
```

then `docker compose up -d` to apply. Any request can still override per-call (see below).

### Audition voices in the browser (Gradio demo)

Rather than restart-and-listen, run the UI and try every speaker, language and *instruct*
interactively:

```bash
docker compose --profile demo up demo      # then open http://127.0.0.1:7861
```

Want a brand-new voice that isn't one of the nine, *without* cloning? Point the model at the
**VoiceDesign** variant and describe the voice in natural language — see "Other models" below.

## Using the API

The service is reachable at `http://127.0.0.1:8001`. Two interfaces are available.

### OpenAI-compatible (drop-in)

`POST /v1/audio/speech` matches OpenAI's TTS API, so existing OpenAI client code/SDKs work by
just pointing the base URL here. OpenAI voice names (`alloy`, `nova`, …) are mapped onto Qwen
speakers; native names (`vivian`, `ryan`, …) also work.

```bash
curl -s http://127.0.0.1:8001/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"Hello there.","voice":"nova","response_format":"mp3"}' \
  -o hello.mp3
```

| Field | Notes |
|-------|-------|
| `input` | text to speak (required) |
| `voice` | OpenAI name or Qwen speaker; omitted → `QWEN_TTS_VOICE` |
| `response_format` | `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm` |
| `speed` | 0.25–4.0 (default 1.0) |
| `instructions` | optional delivery control, e.g. "say it sadly" |
| `model` | accepted and ignored (one model is served) |

Python (official OpenAI SDK):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="not-needed")
client.audio.speech.create(model="tts-1", voice="ryan", input="Hello from Qwen.").stream_to_file("out.mp3")
```

### Native

`POST /tts` returns a WAV and exposes the `instruct` control directly:

```bash
curl -s http://127.0.0.1:8001/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"And now, cheerfully!","language":"english","speaker":"ryan","instruct":"upbeat and cheerful"}' \
  -o out.wav
```

**Which to use?** Use the **OpenAI** endpoint for compatibility with existing tooling and for
format/speed options. Use **native** `/tts` when you want the WAV directly and the simplest
request shape. Both run the same model.

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `QWEN_TTS_VOICE` | `vivian` | default speaker |
| `QWEN_TTS_LANGUAGE` | `auto` | default language |
| `QWEN_TTS_MODEL` | `…1.7B-CustomVoice` | model variant (see below) |
| `QWEN_TTS_ATTN` | `sdpa` | attention backend — **keep `sdpa`** (see notes) |
| `QWEN_TTS_DEVICE` | `cuda:0` | `cpu` to run without a GPU |
| `HSA_OVERRIDE_GFX_VERSION` | _(unset)_ | unsupported GPUs only — set via a local override (see below) |
| `RENDER_GID` / `VIDEO_GID` | host-specific | GPU device-node access (set in step 1) |

### Other models

Swap `QWEN_TTS_MODEL` to change capability:

- `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` — preset speakers (default).
- `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` — lighter/faster, lower memory.
- `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` — create new voices from a text description.

Re-run the `download` step after changing the model.

## Notes & troubleshooting

- **Keep `QWEN_TTS_ATTN=sdpa`.** The `eager` backend hangs the 780M GPU; `sdpa` is stable and
  also faster/leaner everywhere. `flash_attention_2` is an optional speed-up on supported cards
  if you install flash-attn.
- **`Permission denied` on `/dev/kfd`** — `RENDER_GID`/`VIDEO_GID` in `.env` don't match your
  host; regenerate them (step 1).
- **Out of memory / slow** — switch to the `0.6B` model.
- **Security** — the service binds to `127.0.0.1` only, runs as a non-root user with a
  read-only root filesystem and all Linux capabilities dropped. GPU passthrough (`/dev/kfd`) is
  not a hardware sandbox, but weights are fetched in a separate step so the serving container
  needs no internet access.
- **Performance** — on the 780M iGPU, expect roughly 2–3× slower than real time; an RX 7900 is
  far faster. The model is loaded once at startup and kept warm.
