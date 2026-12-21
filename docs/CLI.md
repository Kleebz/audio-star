# Command reference

Use `./render_book.sh --help` for a short guide and `--help-all` for
the full list. Both work before installing speech dependencies.
The [usage guide](USAGE.md) has worked examples.

The table lists direct Python defaults. The Bash launcher uses the
[promoted profile](ENVIRONMENTS.md) or Faster-Qwen CUDA when unset. A [profile](HARDWARE.md) supplies its own defaults.
CLI flags can override individual settings.

| Flag | Default | Description |
|---|---|---|
| `input` | — | TXT or EPUB file |
| `--batch DIRECTORY` | off | [Render a folder](USAGE.md#render-a-folder) of EPUB and TXT files sequentially in filename order. Replaces the input file. |
| `--continue-on-error` | on | Continue past individual book failures and return a nonzero exit code if any failed |
| `--fail-fast` | off | Stop a batch on the first render failure or block it if a preflight fails |
| `--cooldown SECONDS` | 0 | Wait between books in a batch |
| `-h`, `--help` | off | Show the short guide with examples |
| `--help-all` | off | Show grouped options for all engines and profiles |
| `--engine` | `kokoro` | `kokoro`, `pocket`, `qwen`, `qwen-cpp`, `vox`, `fish` or `adapter` |
| `--voice` | engine default | Built-in voice, Kokoro blend or Vox/Fish reference WAV |
| `--lang` | inferred | Kokoro language code; Pocket/Qwen default to English; Vox/Fish auto-detect |
| `--device` | `auto` | `auto`, `cpu` or `cuda` for most built-ins, `vulkan` for `qwen-cpp`. Adapters define their own devices. |
| `--style` | audiobook direction | Qwen preset, Vox or Fish: natural-language acting instruction |
| `--qwen-dtype` | `auto` | Qwen: `auto`, `float32`, `float16`, `bfloat16` |
| `--qwen-decoder` | `auto` (`staged` with Faster-Qwen) | Qwen: `cpu`, simultaneous `cuda`, or separate `staged` GPU passes; auto offloads FP32 |
| `--reuse-cpu-cache` | off | Explicitly import matching CPU-decoded WAVs into a staged render without changing the source cache |
| `--qwen-reference` | — | Qwen Base: reference WAV for a consistent custom narrator |
| `--qwen-reference-text` | matching TXT | Exact reference transcript |
| `--qwen-base-text-mode` | `full` | Qwen Base: full or incremental (`streaming`) text conditioning; compare for pacing |
| `--vox-dtype` | `auto` | Vox: runtime precision (FP16 on Pascal for GPU) |
| `--vox-reference-text` | — | Vox: exact transcript for continuation conditioning |
| `--audiocpp-server` | portable install | qwen-cpp Linux Vulkan server executable |
| `--qwen-gguf` | pinned local snapshot | qwen-cpp 1.7B Base Q8_0 v2 [weights](INSTALL.md#qwen-via-audiocpp) |
| `--audiocpp` | auto-detect | Fish: local audio.cpp executable |
| `--fish-model` | auto-detect | Fish: local GGUF checkpoint |
| `--fish-backend` | `vulkan` | Fish: Vulkan, CUDA or CPU |
| `--fish-reference-text` | matching TXT | Fish: reference transcript |
| `--fish-seed` | 342 | Fish: sampling seed |
| `--speed` | 1.0 | Speech speed, 0.5–2.0 |
| `--paragraph-pause` | 0.45 | Added silence after paragraphs, seconds |
| `--sentence-pause` | 0.15 | Added silence at within-paragraph segment joins, seconds |
| `--chunk-chars` | engine-specific | 32–400 chars (Kokoro/Pocket), 32–450 for qwen-cpp, up to 800 Qwen/Vox/Fish; defaults 320/400/550/550/550 |
| `--continuous-context` | off | Group short adjacent paragraphs/heading within a segment for contextual delivery; experiment with Qwen/Vox |
| `--pronunciations` | — | JSON pronunciation overrides |
| `--audio-checks` | on in the launcher and built-in Qwen profiles | Check replay, long pauses and volume without transcription |
| `--audit` | off | Add local Whisper transcription and include acoustic checks |
| `--audit-language en` | automatic | Assume English for a full Whisper audit |
| `./render_book.sh --audit-book FILE.m4b` | separate diagnostic | Check an existing M4B with its sync JSON. Add `--chapter N` to limit the check |
| `--audit-python` | auto | Python runtime with audio audit requirements (checks current, `.venv-audit`, or `.venv`) |
| `--audit-model` | `large-v3` | Faster-Whisper checkpoint used for verification |
| `--audit-device` | `auto` | Try CUDA then CPU for Whisper, or require `cuda` or `cpu` |
| `--sync-text` | off (on via launcher) | Export synchronized original text as JSON and WebVTT |
| `--readalong-epub` | off | Also export an EPUB 3 with Media Overlays and embedded AAC audio (combined M4B only) |
| `--readalong-language` | EPUB language or `en` | BCP 47 language tag for the narrated EPUB |
| `--preview [WORDS]` | off | Approx. N words of selected/first chapter, ending at a sentence boundary when possible |
| `--chapter N` | all | Select a 1-based chapter |
| `--regen-chapter N` | off | Audition a replacement chapter for a completed book |
| `--chapter-pronunciations FILE` | off | Pronunciation JSON for the replacement chapter only |
| `--accept-chapter N` | off | Rebuild the local book with the latest completed take |
| `--inspect` | off | List detected chapters, no synthesis |
| `--list-profiles [--json]` | off | List built-in and private profiles without loading speech engines |
| `--profile NAME` | optional | Select a profile in `profiles/` or `profiles/private/`, or pass an explicit TOML path |
| `--doctor [--json]` | off | Inspect hardware and the selected Python environment |
| `--validate [--json]` | off | Exercise sample interruption, recovery and M4B export with a profile |
| `--repeat N` | 1 | Include the sample 1–50 times in a validation run |
| `--adapter FILE`, `--adapter-model ID`, `--adapter-rate HZ` | off | Configure a trusted Python waveform adapter with `--engine adapter` |
| `--import-report` | off | Print the source verification summary and excluded text as JSON, then exit |
| `--offline` / `--no-offline` | on with launcher and profiles | Require cached assets or allow initial downloads |
| `--list-voices` | off | List common voice presets for selected engine |
| `--no-unwrap` | off | TXT: retain single line breaks (e.g. poetry) |
| `--format` | `m4b` | `m4b`, `mp3`, or `wav` |
| `--split` | off | Per-chapter files |
| `--bitrate KBPS` | 96 (64 via launcher) | Compressed audio bitrate |
| `--title`, `--author` | EPUB metadata / filename | Library metadata |
| `--cover PATH`, `--no-cover` | source EPUB cover | Specify an alternate local image, or omit cover art |
| `--fast` / `--no-fast` | off (on for Faster-Qwen) | Use staged FP32 CUDA graphs or select standard Qwen |
| `--qwen-size` | `1.7b` | Select `1.7b` or `0.6b` for staged Base narration |
| `--compact-cache` | off (on for staged Qwen) | Reclaim token-backed WAVs in new staged caches after verified success |
| `--keep-cache` | off | Keep speech tokens, chapter/segment WAVs and verifier checkpoints for other exports |
| `--cached-only` | off | Fail rather than synthesize if the required complete chapter cache is missing |
| `--cache-status` | off | Show reusable chapters, decoded segments and token-only checkpoints without rendering |
| `--preflight` | off | Check the input and estimate resources, then exit without rendering |
| `--library` / `--no-library` | off (on via launcher) | Organize finished books under `OUT/library` or use the legacy flat layout |
| `--library-layout {title,author}` | title for new books | Choose `Title/` or `Author/[Series/]Title/`. Enables library mode. Omit to reuse earlier author folders. |
| `--series`, `--series-number` | EPUB metadata | Override series and numeric position in library mode |
| `--out` | `out` | Parent directory for exports |
| `--cache-dir PATH` | output dir (hidden project cache via launcher) | Working chapter/segment and audit cache directory |
