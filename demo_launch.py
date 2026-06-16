"""Launch the packaged qwen-tts Gradio demo, but force attn_implementation="sdpa".

The stock `qwen-tts-demo` defaults to flash_attention_2 (not installed here) and
otherwise resolves attention in a way that hangs the Radeon 780M (gfx1103): the
config reports "sdpa" but sub-components fall back to eager, which hangs. Passing
"sdpa" *explicitly* propagates to every component and is stable. So we monkeypatch
from_pretrained to FORCE the attention implementation from QWEN_TTS_ATTN (default
"sdpa"), overriding whatever the demo computes, then hand off to its argparse main().

On the prod 7900 you can set QWEN_TTS_ATTN=flash_attention_2 (if installed) here too.

Usage (same args as qwen-tts-demo):
  python demo_launch.py Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --ip 0.0.0.0 --port 7860
"""

import os

from qwen_tts.inference import qwen3_tts_model as _qm

_FORCE_ATTN = os.environ.get("QWEN_TTS_ATTN", "sdpa")
_orig_from_pretrained = _qm.Qwen3TTSModel.from_pretrained.__func__


def _from_pretrained_forced(cls, *args, **kwargs):
    kwargs["attn_implementation"] = _FORCE_ATTN  # override the demo's choice
    return _orig_from_pretrained(cls, *args, **kwargs)


_qm.Qwen3TTSModel.from_pretrained = classmethod(_from_pretrained_forced)

from qwen_tts.cli.demo import main  # noqa: E402  (import after the patch)

if __name__ == "__main__":
    main()
