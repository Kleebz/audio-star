# Audio-Star — agent quick reference

Audio-Star converts local TXT/EPUB books to chaptered audiobooks. Use the
user's established workflow for routine requests. For installation and
engine-specific dependencies see [README.md](README.md).

## New machines and models

1. Read [hardware profiles](docs/HARDWARE.md). Start with
   `python3 audiobook.py --doctor --json`, then repeat with `--profile NAME`
   to inspect that interpreter. Check installed acceleration and weights
   before selecting an engine. Never assume a contributor owns a GTX 1080 Ti.
2. Prefer an existing profile or edit an ignored `profiles/local-my-pc.toml`
   copy. Use isolated dependencies. Review code before executing profiles
   or adapters. Confirm large downloads with the user.
3. For new engines follow [the adapter contract](docs/ADDING_A_MODEL.md).
   Keep library output, import checks and recovery in the shared pipeline.
   Keep hardware-specific tuning in the adapter or profile.
4. Run `./render_book.sh --profile NAME --validate --json` on the bundled
   sample. For Windows use `python audiobook.py --profile NAME --validate --json`.
   Check [validation](docs/VALIDATION.md), [tuning](docs/OPTIMIZATION.md)
   and [troubleshooting](docs/TROUBLESHOOTING.md). Mark untested setups
   experimental. Report the resolved device and limitations. Only share
   sanitized results with permission.

## Maintainer's existing workflow

Run from the repository root (quote paths containing whitespace):

```bash
./render_book.sh "/path/to/book.epub"
```

The launcher uses Faster-Qwen with Qwen3-TTS 1.7B Base, FP32 CUDA
speech-token generation followed by a separate FP32 CUDA waveform-decode pass
(one model in VRAM at a time), full text per segment, natural speed,
paragraph-aware chunks, local text audit, chaptered M4B (64 kbps AAC), and
synchronized text. It uses `.venv-qwen-fast/bin/python` and the bundled original
synthetic narrator `voices/american-literary.wav` plus its `.txt` transcript.
The audit uses `.venv-audit` or `.venv` after synthesis. Whisper tries CUDA
first, then resumes on CPU if the GPU fails. Use `--audit-device cuda` to
require CUDA or `--audit-device cpu` to force CPU for new transcriptions.
This is the tested Linux GTX 1080 Ti setup. On another machine, include
`--profile NAME` in the following recipes as appropriate.

## Command recipes

```bash
# Inspect chapter numbers and word counts; no model load.
./render_book.sh "book.epub" --inspect

# Check language, chapters, runtime, space, VRAM and conflicts without rendering.
./render_book.sh "book.epub" --preflight

# Review source exclusions as JSON without rendering or writing files.
./render_book.sh "book.epub" --import-report

# Override missing series information.
./render_book.sh "book.epub" --series "Series Name" --series-number 2

# Audition a complete sentence-bounded passage in a chosen chapter.
./render_book.sh "book.epub" --chapter 3 --preview 150

# Regenerate one whole chapter of a finished local book. Listen in out/previews/.
./render_book.sh "book.epub" --regen-chapter 3

# Only after the listener approves the latest preview, rebuild the local book.
./render_book.sh "book.epub" --accept-chapter 3

# Resume a book started with standard Qwen before the default changed.
./render_book.sh "book.epub" --no-fast

# Use the previous bitrate with the new runtime.
./render_book.sh "book.epub" --bitrate 128

# Keep lossless WAVs, or rebuild them from a compact cache for later exports.
./render_book.sh "book.epub" --keep-cache

# Generate a full TXT book, with library metadata and an optional cover.
./render_book.sh "book.txt" --title "Book Title" --author "Author" --cover "cover.jpg"

# Generate a book in a different output directory.
./render_book.sh "book.epub" --out "/path/to/audiobooks"

# Generate M4B and a single-file EPUB with synchronized audio.
./render_book.sh "book.epub" --readalong-epub

# Export already-completed audio as separate MP3 chapters without synthesis.
./render_book.sh "book.epub" --cached-only --format mp3 --split --out out_mp3

# Inspect completed WAVs and token checkpoints without rendering.
./render_book.sh "book.epub" --cache-status

# Finish verification and export from completed chapters, requiring GPU audit.
./render_book.sh "book.epub" --cached-only --audit-device cuda

# Continue a book started with the previous CPU-decoder profile.
./render_book.sh "book.epub" --reuse-cpu-cache

# Use another synthetic/consented reference WAV with its matching .txt file.
./render_book.sh "book.epub" --qwen-reference "voices/another-voice.wav"

# First-time model downloads only; ordinary runs use cached models offline.
./render_book.sh "book.epub" --no-offline
```

## Outputs and recovery

- Scan `out/library/` in Audiobookshelf. The launcher writes
  `Author/Title/Title.m4b` or `Author/Series/2 - Title/Title.m4b`, plus
  `.m4b.sync.json`, `.m4b.vtt`, `metadata.opf`, the original EPUB and
  `cover.jpg` when available. `--readalong-epub` adds a narrated EPUB.
- `--out` sets the parent of `library/`, `reports/` and `previews/`.
  Single chapters go to previews. Choose another output root for an alternate
  edition, profile or format. `--no-library` restores flat exports.
- To copy a legacy book with adjacent sync and VTT files, run
  `.venv/bin/python organize_book.py "out/old.m4b" "source.epub"`.
  It verifies hashes and does not re-encode audio or remove originals.
- Automatic preflight flags suspect chapters and checks disk space and
  conflicting jobs. Confirm the source before overriding a language mismatch
  with `--lang`. Estimates are approximate.
- Whole-book import verification runs before previews and synthesis. Check
  `--import-report` for excluded text and `--inspect` for current numbering.
  Library renders save `out/reports/*.import.json` separately from the speech
  audit. Keep reports local. They can contain source excerpts.
- Chapter replacement needs the original input, matching cache, sync JSON and
  local audio. Repeat the original runtime, output and bitrate options for
  both steps. Use `--inspect` for numbering. For chapter-specific rules,
  add `--chapter-pronunciations fixes.json` only to `--regen-chapter`.
  Repeat an interrupted preview to resume it or a finished one for a new
  take. Accept one chapter at a time. See [chapter repair](README.md#replace-a-chapter).
- The synchronized JSON is the future AI-assistant integration format.
  It contains original text and narration-segment timestamps, not word-level
  alignment. Keep it with the corresponding audio file.
- Speech-token, lossless chapter/segment and audit checkpoints live in
  `.cache/audio-star-renders/`, separate from finished books. Resume an
  interrupted job at either pass by rerunning the same command. Keep all synthesis options
  identical. A CUDA OOM retries once in the active stage.
- The launcher compacts new staged caches after validated export with no
  review flags. It retains tokens and transcripts. Existing unmarked caches
  are preserved. `--keep-cache` keeps WAVs or rebuilds them from tokens.
  `--cached-only` requires completed chapter WAVs. `--no-keep-cache` removes
  the matching working cache after success without review flags.
- Faster-Qwen 1.7B is the default. `--no-fast` selects standard Qwen in
  `.venv-qwen`. Keep the same runtime and size on resume. `--reuse-cpu-cache`
  and `--qwen-decoder cpu` automatically select standard Qwen. Bitrate changes
  reuse synthesis checkpoints. See [BENCHMARKS.md](BENCHMARKS.md).
- New Faster-Qwen runs use full text. An exact earlier incremental cache
  resumes automatically unless a matching full cache exists. Use
  `--qwen-base-text-mode streaming` to select the earlier mode explicitly
  or `--qwen-base-text-mode full` to force full text. For an older standard
  full-text job include `--no-fast`. Context exhaustion splits only the
  affected passage. Retain nested `.parts` folders when resuming.
- For a book started under the previous CPU-decoder default, add
  `--reuse-cpu-cache` to the original command to import matching complete WAVs
  without changing the old cache. Add `--cache-status` first to check reuse
  without rendering. Alternatively use `--qwen-decoder cpu` to retain the old
  workflow. New books do not need the migration flag.
- The audit reuses matching transcripts across devices and checks for
  omissions and repetitions, including nearly identical replayed audio.
  Review flagged passages by listening. It cannot judge acting or reliably
  score pronunciation. `--no-audit` is available when explicitly wanted.
  Check `listening_warnings` in the audit JSON for chapter-relative times
  of long silences and unusual levels. These are advisory only.
- A full novel can take many hours on the GTX 1080 Ti. Do not start a lengthy
  render when the user only wants a command or preview. Prefer natural pacing
  over speed adjustments and use the established narrator unless asked otherwise.
- Avoid deleting real books, retained caches, environments, or model weights
  without the user's request. Do not rerun benchmarks unless needed.

## Development

For the next round of full-book improvements, start with
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). It tracks the listening
decision, resume reporting, validation, and safe cache cleanup.

The original `audiobook.py` CLI still supports Kokoro, Pocket, VoxCPM2 and Fish
in their separate environments. Use the README for engine-specific options.
For model-free regression checks:

```bash
.venv/bin/python -m pytest -q
```

Keep the selected voice, reusable test fixtures, and generation pipeline in
Git; do not commit generated audiobooks, audition WAVs, logs, or model caches.
