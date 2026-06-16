# Qwen3-TTS on ROCm — containerised HTTP microservice.
#
# Base image ships a ROCm build of PyTorch (ROCm 7.2.4 / torch 2.10 / Python 3.12),
# matching the host's ROCm 7.2.3 driver. Python 3.12 is what qwen-tts recommends.
#
# IMPORTANT: do NOT `pip install torch` here — that would clobber the ROCm wheel with
# a CPU/CUDA build. We install qwen-tts and friends with torch held back via a
# constraints file pinned to the version already present in the base image.
FROM rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0

# Native audio deps: libsndfile (soundfile WAV I/O), sox + ffmpeg (qwen-tts shells
# out to the sox binary for resampling; without it you get "SoX could not be found!").
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 sox ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# The base image already ships a ROCm build of torch (torch>=2.0.0), which is all
# qwen-tts requires — so a plain install keeps it (pip won't upgrade an
# already-satisfied dependency without --upgrade). Do NOT pin torch to its exact
# "+rocm...gitHASH" local version: that version doesn't exist on PyPI and makes
# the resolver fail. The hip assert below is the safety net against a wrong torch.
RUN pip install --no-cache-dir \
        qwen-tts \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.30" \
        soundfile

# Fail the build loudly if torch is no longer a ROCm (HIP) build.
RUN python -c "import torch; assert torch.version.hip, 'torch is not a ROCm build! hip=%r' % torch.version.hip; print('OK: torch', torch.__version__, 'hip', torch.version.hip)"

# Run as a non-root user. The GPU device nodes (/dev/kfd, /dev/dri/*) are owned
# by the host's 'render'/'video' groups, whose GIDs vary per host. Rather than
# bake those GIDs in here, compose injects them at runtime via `group_add`
# (see docker-compose.yml) so the image stays host-portable.
RUN useradd -m -u 1001 appuser

WORKDIR /app
COPY server.py demo_launch.py /app/

# Weights live on a mounted volume at /hf (compose) so they persist AND stay
# outside ~/.cache. The rootfs is read-only at runtime, so every "wants to write a
# cache" path must be writable: compose mounts a tmpfs over ~/.cache, which covers
# the ROCm/HIP/MIOpen runtime kernel caches — and writing those is exactly what a
# read-only rootfs otherwise turns into a GPU hang on gfx1103. The /tmp redirects
# below cover caches that live OUTSIDE ~/.cache: NUMBA_CACHE_DIR is critical
# (librosa's @jit(cache=True) won't import without it); MIOpen's perf db defaults
# to ~/.config, so it's redirected too.
#
# QWEN_TTS_ATTN=sdpa is REQUIRED on the Radeon 780M (gfx1103): the "eager"
# attention path hangs the GPU ("HW Exception ... GPU Hang"), while PyTorch's
# sdpa kernel is stable. MIOPEN_FIND_MODE=2 (immediate) avoids the broken
# conv-benchmark timing on gfx1103 ("Invalid elapsed time detected").
ENV HF_HOME=/hf \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/xdg \
    MIOPEN_FIND_MODE=2 \
    MIOPEN_USER_DB_PATH=/tmp/miopen \
    MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen \
    QWEN_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    QWEN_TTS_VOICE=vivian \
    QWEN_TTS_LANGUAGE=auto \
    QWEN_TTS_ATTN=sdpa \
    QWEN_TTS_DEVICE=cuda:0 \
    QWEN_TTS_DTYPE=bfloat16 \
    PORT=8000

# Pre-create the weights dir owned by appuser. When the named volume is first
# mounted at /hf, Docker initialises the empty volume with this ownership, so the
# non-root user can write downloaded weights (otherwise the volume is root-owned).
RUN mkdir -p /hf && chown -R appuser:appuser /hf

USER appuser
EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
