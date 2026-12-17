#!/usr/bin/env bash
# Quality-first local audiobook profile. Additional audiobook.py flags can
# override these defaults (e.g. --preview, --split, --format mp3, --out).
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Profile selection must happen before the Qwen-only defaults are applied.
tool=false
profile=false
if [[ $# == 0 ]]; then exec python3 "$root/cli_options.py"; fi
for arg in "$@"; do
  case "$arg" in
    --) break ;;
    --profile|--profile=*|--list-profiles) profile=true ;;
    -h|--help|--help-all) exec python3 "$root/cli_options.py" "$@" ;;
    --doctor|--validate) tool=true ;;
  esac
done
if [[ "$profile" == true ]]; then exec python3 "$root/profile_cli.py" "$@"; fi
if [[ "$tool" == true ]]; then
  exec python3 "$root/profile_cli.py" --profile gtx-1080-ti "$@"
fi
# Legacy decoder and migration commands must keep using their original
# environment and cache. An explicit runtime selection always takes priority.
runtime=auto
decoder=staged
precision=float32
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
  esac
done
if [[ "$runtime" == auto ]]; then
  if [[ "$migrate" == false && "$decoder" == staged && "$precision" == float32 ]]; then
    runtime=--fast
  else
    runtime=--no-fast
  fi
  set -- "$runtime" "$@"
fi
environment=.venv-qwen
if [[ "$runtime" == --fast ]]; then
  environment=.venv-qwen-fast
else
  # Preserve the profile used by earlier standard and CPU-decoder renders.
  set -- --qwen-base-text-mode streaming "$@"
fi
python="${AUDIOSTAR_QWEN_PYTHON:-$root/$environment/bin/python}"
narrator="${AUDIOSTAR_NARRATOR:-$root/voices/american-literary.wav}"
if [[ ! -x "$python" ]]; then
  printf 'Qwen Python environment missing: %s\nSee docs/INSTALL.md for installation.\n' "$python" >&2
  exit 1
fi
exec "$python" "$root/audiobook.py" \
  --engine qwen --qwen-reference "$narrator" \
  --device cuda --qwen-dtype float32 --qwen-decoder staged \
  --continuous-context \
  --library --format m4b --bitrate 64 --audit --sync-text --compact-cache --offline \
  --out "$root/out" --cache-dir "$root/.cache/audio-star-renders" "$@"
