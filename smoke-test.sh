#!/usr/bin/env bash
# End-to-end smoke test against a running qwen-tts service (docker compose up).
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8001}"

echo "== /health =="
curl -fsS "$BASE/health" | python3 -m json.tool

echo
echo "== /voices =="
curl -fsS "$BASE/voices" | python3 -m json.tool

echo
echo "== /tts (speaker=vivian) -> tts_vivian.wav =="
curl -fsS -X POST "$BASE/tts" \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello from Qwen3 TTS running on ROCm.","language":"english","speaker":"vivian"}' \
  -o tts_vivian.wav
echo "wrote $(du -h tts_vivian.wav | cut -f1) tts_vivian.wav"

echo
echo "== /tts (speaker=ryan, instruct=cheerful) -> tts_ryan.wav =="
curl -fsS -X POST "$BASE/tts" \
  -H 'Content-Type: application/json' \
  -d '{"text":"And this is a different voice, with a cheerful delivery.","language":"english","speaker":"ryan","instruct":"say it in a cheerful, upbeat tone"}' \
  -o tts_ryan.wav
echo "wrote $(du -h tts_ryan.wav | cut -f1) tts_ryan.wav"

echo
echo "== OpenAI /v1/audio/speech (voice=nova, mp3) -> openai.mp3 =="
curl -fsS -X POST "$BASE/v1/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"The OpenAI compatible endpoint works.","voice":"nova","response_format":"mp3"}' \
  -o openai.mp3
echo "wrote $(du -h openai.mp3 | cut -f1) openai.mp3"

echo
echo "Done. Play with: ffplay -nodisp -autoexit tts_vivian.wav  (or any WAV player)"
