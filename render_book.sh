#!/usr/bin/env bash
# Quality-first local audiobook profile. Additional audiobook.py flags can
# override these defaults (e.g. --preview, --split, --format mp3, --out).
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Legacy decoder and migration commands must keep using their original
# environment and cache. An explicit runtime selection always takes priority.
runtime=auto
decoder=staged
precision=float32
conditioning=streaming
migrate=false
options=("$@")
for i in "${!options[@]}"; do
  option=${options[i]}
  value=${option#*=}
  if [[ "$option" != *=* ]]; then value=${options[i+1]-}; fi
  case "$option" in
    --) break ;;
    --fast|--no-fast) runtime=$option ;;
    --reuse-cpu-cache) migrate=true ;;
    --qwen-decoder|--qwen-decoder=*) decoder=$value ;;
    --qwen-dtype|--qwen-dtype=*) precision=$value ;;
    --qwen-base-text-mode|--qwen-base-text-mode=*) conditioning=$value ;;
  esac
done
if [[ "$runtime" == auto ]]; then
  if [[ "$migrate" == false && "$decoder" == staged && "$precision" == float32 && "$conditioning" == streaming ]]; then
    runtime=--fast
  else
    runtime=--no-fast
  fi
  set -- "$runtime" "$@"
fi
environment=.venv-qwen
if [[ "$runtime" == --fast ]]; then environment=.venv-qwen-fast; fi
python="${AUDIOSTAR_QWEN_PYTHON:-$root/$environment/bin/python}"
narrator="${AUDIOSTAR_NARRATOR:-$root/voices/american-literary.wav}"
if [[ ! -x "$python" ]]; then
  printf 'Qwen Python environment missing: %s\nSee README.md for installation.\n' "$python" >&2
  exit 1
fi
exec "$python" "$root/audiobook.py" \
  --engine qwen --qwen-reference "$narrator" \
  --device cuda --qwen-dtype float32 --qwen-decoder staged \
  --qwen-base-text-mode streaming --continuous-context \
  --library --format m4b --bitrate 64 --audit --sync-text --compact-cache --offline \
  --out "$root/out" --cache-dir "$root/.cache/audio-star-renders" "$@"
