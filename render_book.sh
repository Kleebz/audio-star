#!/usr/bin/env bash
# Quality-first local audiobook profile. Additional audiobook.py flags can
# override these defaults (e.g. --preview, --split, --format mp3, --out).
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="${AUDIOSTAR_QWEN_PYTHON:-$root/.venv-qwen/bin/python}"
narrator="${AUDIOSTAR_NARRATOR:-$root/voices/american-literary.wav}"
if [[ ! -x "$python" ]]; then
  printf 'Qwen Python environment missing: %s\nSee README.md for installation.\n' "$python" >&2
  exit 1
fi
exec "$python" "$root/audiobook.py" \
  --engine qwen --qwen-reference "$narrator" \
  --device cuda --qwen-dtype float32 --qwen-decoder cpu \
  --qwen-base-text-mode streaming --continuous-context \
  --format m4b --bitrate 128 --audit --sync-text --keep-cache --offline \
  --out "$root/out" --cache-dir "$root/.cache/audio-star-renders" "$@"
