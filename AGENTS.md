# Audio-Star — agent quick reference

Audio-Star converts local TXT/EPUB books to chaptered audiobooks. The primary
workflow is **quality-first Qwen3-TTS**, not another round of model or voice
benchmarking. Use this file for routine CLI requests; consult `README.md` only
for installation, alternative engines, or implementation details.

## Preferred workflow

Run from the repository root (quote paths containing whitespace):

```bash
./render_book.sh "/path/to/book.epub"
```

The launcher selects the tested Qwen3-TTS 1.7B Base configuration: FP32 CUDA
synthesis, CPU waveform decoder, incremental text conditioning, natural speed,
paragraph-aware chunks, local text audit, chaptered M4B (128 kbps AAC), and
synchronized text. It uses `.venv-qwen/bin/python` and the bundled original
synthetic narrator `voices/american-literary.wav` plus its `.txt` transcript.
The audit uses `.venv-audit` or `.venv` and runs separately from synthesis.
On the existing GTX 1080 Ti setup, everything is already configured locally.

## Command recipes

```bash
# Inspect chapter numbers and word counts; no model load.
./render_book.sh "book.epub" --inspect

# Audition a complete sentence-bounded passage in a chosen chapter.
./render_book.sh "book.epub" --chapter 3 --preview 150

# Generate a full TXT book, with library metadata and an optional cover.
./render_book.sh "book.txt" --title "Book Title" --author "Author" --cover "cover.jpg"

# Generate a book in a different output directory.
./render_book.sh "book.epub" --out "/path/to/audiobooks"

# Generate M4B and a single-file EPUB with synchronized audio.
./render_book.sh "book.epub" --readalong-epub

# Export already-completed audio as separate MP3 chapters without synthesis.
./render_book.sh "book.epub" --cached-only --format mp3 --split

# Use another synthetic/consented reference WAV with its matching .txt file.
./render_book.sh "book.epub" --qwen-reference "voices/another-voice.wav"

# First-time model downloads only; ordinary runs use cached models offline.
./render_book.sh "book.epub" --no-offline
```

## Outputs and recovery

- Default final output: `out/Book.m4b`, `Book.m4b.sync.json`, and
  `Book.m4b.vtt`; the audit report is `*.audit.json`. EPUB cover/title/author
  are extracted automatically. `--readalong-epub` adds `Book.readalong.epub`.
- The synchronized JSON is the future AI-assistant integration format.
  It contains original text and narration-segment timestamps, not word-level
  alignment. Keep it with the corresponding audio file.
- Lossless chapter/segment and audit checkpoints live in
  `.cache/audio-star-renders/`, separate from finished books. Resume an
  interrupted job by rerunning the same command. Keep all synthesis options
  identical to reuse its cache. `--cached-only` fails rather than generating
  missing audio. `--no-keep-cache` opts out of retained caches.
- The local audit detects likely omissions/repetition, not pronunciation or
  acting quality. `--no-audit` is available when explicitly wanted.
- A full novel can take many hours on the GTX 1080 Ti. Do not start a lengthy
  render when the user only wants a command or preview. Prefer natural pacing
  over speed adjustments and use the established narrator unless asked otherwise.
- Avoid deleting real books, retained caches, environments, or model weights
  without the user's request. Do not rerun benchmarks unless needed.

## Development

The original `audiobook.py` CLI still supports Kokoro, Pocket, VoxCPM2 and Fish
in their separate environments. Use the README for engine-specific options.
For model-free regression checks:

```bash
.venv/bin/python -m pytest -q
```

Keep the selected voice, reusable test fixtures, and generation pipeline in
Git; do not commit generated audiobooks, audition WAVs, logs, or model caches.
