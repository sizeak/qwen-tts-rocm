"""FastAPI wrapper around the qwen-tts package (CustomVoice model), with an
OpenAI-compatible TTS endpoint.

The model is loaded once at startup and kept warm on the GPU; requests reuse it.
This is the stable HTTP boundary the app will target later — keep it thin.

Endpoints:
  GET  /health             sanity info (device, torch HIP version, model id)
  GET  /voices             supported preset speakers + languages
  POST /tts                native: {text, language, speaker, instruct} -> audio/wav
  POST /v1/audio/speech    OpenAI-compatible: {input, voice, response_format, ...}
  GET  /v1/models          OpenAI-compatible model list (probe endpoint)

Voice cloning is intentionally absent: CustomVoice uses preset speakers, not
reference-clip cloning. To add new voices later WITHOUT cloning, use the
Qwen3-TTS-…-VoiceDesign model's generate_voice_design (natural-language voice
description) — a separate model variant.

Config via env (see Dockerfile / docker-compose.yml):
  QWEN_TTS_MODEL     HF model id (default 1.7B CustomVoice; set 0.6B to lighten the iGPU)
  QWEN_TTS_VOICE     default speaker when a request omits one (default "vivian")
  QWEN_TTS_LANGUAGE  default language (default "auto")
  QWEN_TTS_ATTN      attn_implementation: "sdpa" (default), "eager", "flash_attention_2"
                     NOTE: "eager" hangs the Radeon 780M (gfx1103) GPU — keep "sdpa" there.
  QWEN_TTS_DEVICE    torch device map (default "cuda:0"; set "cpu" to run without a GPU)
  QWEN_TTS_DTYPE     "bfloat16" (default), "float16", or "float32" (use float32 on CPU)
"""

import io
import os
import subprocess

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from qwen_tts import Qwen3TTSModel

MODEL_ID = os.environ.get("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
DEFAULT_VOICE = os.environ.get("QWEN_TTS_VOICE", "vivian").lower()
DEFAULT_LANGUAGE = os.environ.get("QWEN_TTS_LANGUAGE", "auto").lower()
ATTN = os.environ.get("QWEN_TTS_ATTN", "sdpa")
DEVICE = os.environ.get("QWEN_TTS_DEVICE", "cuda:0")
DTYPE = getattr(torch, os.environ.get("QWEN_TTS_DTYPE", "bfloat16"))

# OpenAI's named voices mapped onto Qwen's preset speakers, so off-the-shelf
# OpenAI clients work unchanged. Native Qwen speaker names are also accepted.
OPENAI_VOICE_MAP = {
    "alloy": "serena", "echo": "eric", "fable": "ryan", "onyx": "uncle_fu",
    "nova": "vivian", "shimmer": "sohee", "ash": "aiden", "ballad": "dylan",
    "coral": "ono_anna", "sage": "serena", "verse": "ryan",
}

# response_format -> (ffmpeg output format, mime). wav/flac/pcm are handled
# without ffmpeg; the rest are encoded by ffmpeg (installed in the image).
_FFMPEG_FORMATS = {
    "mp3": ("mp3", "audio/mpeg"),
    "opus": ("opus", "audio/opus"),
    "aac": ("adts", "audio/aac"),
    "flac": ("flac", "audio/flac"),
    "wav": ("wav", "audio/wav"),
}

app = FastAPI(title="Qwen3-TTS (ROCm)")
_model: Qwen3TTSModel | None = None


def get_model() -> Qwen3TTSModel:
    if _model is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    return _model


@app.on_event("startup")
def _load_model() -> None:
    global _model
    # ROCm presents to torch as CUDA, so "cuda:0" selects the AMD GPU unchanged.
    _model = Qwen3TTSModel.from_pretrained(
        MODEL_ID, device_map=DEVICE, dtype=DTYPE, attn_implementation=ATTN,
    )


def resolve_voice(voice: str | None) -> str:
    """Map an incoming voice name to a supported Qwen speaker.

    Accepts native Qwen speaker names, OpenAI voice names, or None (-> env default).
    """
    if not voice:
        return DEFAULT_VOICE
    v = voice.lower()
    speakers = set(get_model().model.get_supported_speakers())
    if v in speakers:
        return v
    if v in OPENAI_VOICE_MAP and OPENAI_VOICE_MAP[v] in speakers:
        return OPENAI_VOICE_MAP[v]
    raise HTTPException(
        status_code=400,
        detail=f"unknown voice {voice!r}; choose a Qwen speaker {sorted(speakers)} "
        f"or an OpenAI name {sorted(OPENAI_VOICE_MAP)}",
    )


def _atempo_chain(speed: float) -> str:
    """ffmpeg atempo only accepts 0.5–2.0; chain filters to cover 0.25–4.0."""
    parts: list[float] = []
    while speed < 0.5:
        parts.append(0.5)
        speed /= 0.5
    while speed > 2.0:
        parts.append(2.0)
        speed /= 2.0
    parts.append(round(speed, 4))
    return ",".join(f"atempo={p}" for p in parts)


def encode_audio(wav: np.ndarray, sr: int, fmt: str, speed: float) -> Response:
    fmt = (fmt or "mp3").lower()

    # 24 kHz signed-16-bit little-endian PCM, like OpenAI's "pcm".
    if fmt == "pcm" and speed == 1.0:
        pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        return Response(content=pcm, media_type="audio/pcm")

    # Fast path: soundfile handles wav/flac directly when no speed change needed.
    if speed == 1.0 and fmt in ("wav", "flac"):
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format=fmt.upper())
        return Response(content=buf.getvalue(), media_type=_FFMPEG_FORMATS[fmt][1])

    if fmt != "pcm" and fmt not in _FFMPEG_FORMATS:
        raise HTTPException(status_code=400, detail=f"unsupported response_format {fmt!r}")

    # Everything else (mp3/opus/aac, or any format with speed!=1.0): pipe a WAV
    # through ffmpeg. ffmpeg reads stdin and writes stdout — no temp files, which
    # keeps it happy under the read-only rootfs.
    wav_buf = io.BytesIO()
    sf.write(wav_buf, wav, sr, format="WAV")
    out_fmt, mime = _FFMPEG_FORMATS.get(fmt, ("s16le", "audio/pcm"))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0"]
    if speed != 1.0:
        cmd += ["-filter:a", _atempo_chain(speed)]
    cmd += ["-f", out_fmt, "pipe:1"]
    proc = subprocess.run(cmd, input=wav_buf.getvalue(), capture_output=True)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=f"ffmpeg failed: {proc.stderr.decode()[:500]}")
    return Response(content=proc.stdout, media_type=mime)


# ---------------------------------------------------------------------------
# Native endpoints
# ---------------------------------------------------------------------------
class TTSRequest(BaseModel):
    text: str
    language: str = DEFAULT_LANGUAGE
    speaker: str = DEFAULT_VOICE
    instruct: str | None = None  # e.g. "say it in a cheerful tone"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if _model is not None else "loading",
        "model": MODEL_ID,
        "default_voice": DEFAULT_VOICE,
        "default_language": DEFAULT_LANGUAGE,
        "attn_implementation": ATTN,
        "device_map": DEVICE,
        "dtype": str(DTYPE),
        "torch_version": torch.__version__,
        "torch_hip": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.get("/voices")
def voices() -> dict:
    model = get_model()
    return {
        "speakers": list(model.model.get_supported_speakers()),
        "languages": list(model.model.get_supported_languages()),
        "openai_aliases": OPENAI_VOICE_MAP,
    }


@app.post("/tts")
def tts(req: TTSRequest) -> Response:
    model = get_model()
    kwargs = {"text": req.text, "language": req.language, "speaker": resolve_voice(req.speaker)}
    if req.instruct is not None:
        kwargs["instruct"] = req.instruct
    wavs, sr = model.generate_custom_voice(**kwargs)
    return encode_audio(np.asarray(wavs[0]), sr, "wav", 1.0)


# ---------------------------------------------------------------------------
# OpenAI-compatible endpoints
# ---------------------------------------------------------------------------
class SpeechRequest(BaseModel):
    input: str
    model: str | None = None  # accepted for compatibility; we serve one model
    voice: str | None = None  # OpenAI or Qwen name; None -> env default
    response_format: str = "mp3"  # OpenAI default
    speed: float = 1.0  # 0.25–4.0
    instructions: str | None = None  # gpt-4o-mini-tts style delivery control
    language: str | None = None  # extension: not in OpenAI's schema


@app.post("/v1/audio/speech")
def openai_speech(req: SpeechRequest) -> Response:
    model = get_model()
    if not 0.25 <= req.speed <= 4.0:
        raise HTTPException(status_code=400, detail="speed must be between 0.25 and 4.0")
    kwargs = {
        "text": req.input,
        "language": (req.language or DEFAULT_LANGUAGE).lower(),
        "speaker": resolve_voice(req.voice),
    }
    if req.instructions:
        kwargs["instruct"] = req.instructions
    wavs, sr = model.generate_custom_voice(**kwargs)
    return encode_audio(np.asarray(wavs[0]), sr, req.response_format, req.speed)


@app.get("/v1/models")
def openai_models() -> dict:
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "qwen"}]}
