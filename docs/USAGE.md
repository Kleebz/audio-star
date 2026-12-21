# Using Audio-Star

[Setup](INSTALL.md) · [Profiles](HARDWARE.md) · [CLI reference](CLI.md) · [Troubleshooting](TROUBLESHOOTING.md)

Run commands from the repository root. Add `--profile NAME` for a selected
runtime. Examples using bare `python audiobook.py` require an activated
engine environment.

- [Preparing the text](#check-what-will-be-narrated)
- [Previewing a voice](#audition-a-narrator-before-committing-hours-of-audio)
- [Replacing a chapter](#replace-a-chapter)
- [Custom pronunciations](#custom-pronunciations)
- [Audiobookshelf folders](#audiobookshelf-library)
- [Preflight](#preflight)
- [Rendering a folder](#render-a-folder)
- [Resuming and exporting](#output-and-resume)
- [Synchronized text](#synchronized-text-for-an-interactive-reader)
- [Read-along EPUBs](#epub-read-along-export)
- [Speech audit](#automatic-text-integrity-audit)

## Use the audio.cpp profile

After [Linux Vulkan setup](INSTALL.md#qwen-via-audiocpp), select
`audio-cpp` for a new desktop queue or specify it on the command line.

```sh
./render_book.sh --profile audio-cpp "book.epub" --preview 150
./render_book.sh --profile audio-cpp "book.epub" --preflight
./render_book.sh --profile audio-cpp "book.epub"
```

The same selector works with `--batch` and [new named jobs](ENVIRONMENTS.md).
Use the original profile when resuming existing books. Completed WAVs can be
reused within that profile. A new audio.cpp process starts only when a
passage needs synthesis. Running the same inputs with seed 342 can produce
the same take, including any artifacts. Listen before accepting repairs.

## Quality-first full-book workflow

The launcher uses the [promoted profile](ENVIRONMENTS.md) for single books
and batches. Check it before resuming an unnamed book. An unset selection
uses [Faster-Qwen](INSTALL.md#faster-qwen-on-the-gtx-1080-ti).

```sh
python3 environments.py --status
./render_book.sh book.epub
```

On the maintainer's GTX 1080 Ti, `audio-cpp` runs Qwen3-TTS 1.7B Base
Q8_0 v2 on Vulkan. It keeps WAV checkpoints, runs local audio checks and
exports synchronized text and a 64 kbps chaptered M4B. The bundled narrator
is `voices/american-literary.wav`. Override it with
`--qwen-reference voices/another-narrator.wav`. Install the model locally
before rendering.

```sh
./render_book.sh book.epub --inspect
./render_book.sh book.epub --preflight
./render_book.sh book.epub --import-report
./render_book.sh book.epub --series "Series Name" --series-number 2
./render_book.sh book.epub --preview 120 --chapter 2
./render_book.sh book.epub --title "Book Title" --author "Author Name"
./render_book.sh book.txt --cover cover.jpg
# Inspect resumable checkpoints without rendering:
./render_book.sh book.epub --cache-status
# Keep all WAVs or rebuild them from the retained tokens:
./render_book.sh book.epub --keep-cache
# Repackage retained chapters without loading a speech model:
./render_book.sh book.epub --cached-only --format mp3 --split --out out_mp3
```

The launcher writes [library folders](#audiobookshelf-library) to `out/library/` and checkpoints to
`.cache/audio-star-renders/`. Repeat the same command after an interruption.
On a new staged render, successful verification lets the launcher remove
recoverable WAVs while retaining speech tokens and audit checkpoints. Use
`--keep-cache` for full retention. See [Output and resume](#output-and-resume).
Add `--audit` for optional Whisper transcription or `--no-sync-text` to omit timed text.
The low-level `audiobook.py` CLI also supports Kokoro, VoxCPM2 and Fish.

**Choosing a runtime** — Faster-Qwen took 28.7 seconds versus 63.6 seconds
for standard Qwen on two short passages using the same GTX 1080 Ti, voice
and FP32 model. See [benchmarks and listening notes](../BENCHMARKS.md).
The library uses clean titles. Profile suffixes remain on caches, previews
and legacy flat exports.

```sh
# Resume a Faster-Qwen book started before promoting audio-cpp.
./render_book.sh --fast book.epub
# Resume a standard Qwen render started before the switch to Faster-Qwen.
./render_book.sh book.epub --no-fast --cache-status
./render_book.sh book.epub --no-fast
# Explicitly select a previous Faster-Qwen incremental render.
./render_book.sh book.epub --qwen-base-text-mode streaming
# Try full text in a separate library if an earlier edition exists.
./render_book.sh book.epub --qwen-base-text-mode full --out out_full
# Override the AAC target without changing synthesis or its cache key.
./render_book.sh book.epub --bitrate 128
# Smaller checkpoint, lower VRAM. Use --no-offline for its first download.
./render_book.sh book.epub --qwen-size 0.6b --preview 150
```

Keep the same runtime and size on resume. New Faster-Qwen jobs supply the
whole segment to the model up front for smoother pacing. If only an exact
incremental cache matches, the launcher resumes it automatically. If both
exist, full text wins unless you request `streaming`. Each mode has its own
cache. `--reuse-cpu-cache` and `--qwen-decoder cpu` select standard Qwen
automatically. The standard launcher profile retains incremental input.
For older standard full-text jobs use `--no-fast --qwen-base-text-mode full`.

Faster-Qwen shares 1,024 positions between the reference, text and speech.
When a passage runs out of room the renderer discards the incomplete
speech and retries only that passage in smaller pieces. Each piece gets a
checkpoint, an audit entry and its own synchronized text cue. Keep the
`.parts` directories with the other checkpoints. If even a short passage
cannot fit, try a shorter narrator reference. Automatic pronunciation
substitutions stay off.

### Check what will be narrated

The importer checks the **whole book** before selecting a chapter or preview.
It compares the non-whitespace characters in the extracted chapters, in order,
with the source text after recorded exclusions, restored drop caps and TXT
heading punctuation. A mismatch stops the run before synthesis. The optional speech
audit later checks the recording against the extracted text.

Use `--preflight` for counts and warnings. Use `--import-report` alone to
print the excluded text, reasons and source documents as JSON without loading
models or writing files. Normal library renders save the same information in
`out/reports/*.import.json`. Reports may contain substantial excerpts, so keep
them local. Run `--inspect` to check chapter numbers after cleanup.

The number on the left in `--inspect` is the index for `--chapter`. The
label beside it is what the player shows. For example, a preface can put
`Chapter 1 — The Period` at index 3. The import report lists these labels
in `chapter_titles`.

Audio-Star uses source headings and matching EPUB table-of-contents links.
It formats numbered headings consistently, retains names such as Prologue
and Epilogue, and uses a numbered fallback for untitled EPUB sections.
The same labels appear in M4B markers, split audio tags, synchronized JSON
and read-along navigation. These labels leave spoken text, checkpoint names
and split filenames unchanged. Existing books stay as they are.

- TXT input uses UTF-8. Short dedications, introductions and standalone
  headings survive. Explicit paired Gutenberg markers delimit the book.
- EPUB input follows the reading order, including supplementary text.
  The importer skips identified navigation, marked page numbers, linked
  illustration indexes, empty image labels and Gutenberg boilerplate.
  It keeps captions, prefaces, footnotes and ordinary tables. Decorative
  initials can be restored from marked drop caps. Joined headings such as
  `CHAPTERXXVII` gain a space.
- The check covers parsed text. It cannot read words embedded in pictures,
  judge the meaning of an exclusion or guarantee correct table layout.
  Inspect warnings for text outside the EPUB reading order. The renderer
  leaves those detached resources out of narration.
- Changed extraction rules use a separate cache identity for affected books.
  Keep old checkpoints. Use a fresh `--out` if the existing library folder
  belongs to a different render.

### What makes the book easier to listen to

- Narrative text is grouped into bounded, sentence-aware segments, with longer
  pauses for paragraph boundaries. Hard-wrapped TXT files are reflowed after
  chapter headings are identified.
- EPUBs follow the publisher's reading order and keep inline emphasis inside
  paragraphs. Navigation, scripts and styles are excluded.
- Boundary silence is trimmed, joins are faded gently, and peaks that would clip
  are reduced. Natural internal pauses are retained.
- An optional pronunciation dictionary helps with names and acronyms without
  modifying the original book. Overrides can affect pacing, so they are a
  fallback rather than a required book-preparation step.
- Each segment is saved atomically. Interrupted renders can resume within a
  chapter, and different source texts, engines, voices or synthesis settings
  cannot accidentally reuse one another's recordings.
- Optional local speech verification identifies likely omissions, repeated
  phrases and other text disagreements with chapter-relative timestamps.

## Quick start

```sh
python audiobook.py frankenstein_short.txt
python audiobook.py frankenstein_short.txt --engine pocket
```

Each creates `out/frankenstein_short.m4b`, with chapter markers. To preserve
both full-book renders, use different `--out` directories. The included
`frankenstein_full.txt` is a public-domain full-length test book.

### Audition a narrator before committing hours of audio

For Qwen Base, follow [Voice cloning and excerpt selection](VOICE_CLONING.md)
to prepare a recording, test prose and dialogue, and reuse a private profile.

```sh
python audiobook.py frankenstein_full.txt --inspect
python audiobook.py --list-voices
python audiobook.py --engine pocket --list-voices

# Compare the same first 100 words of the sixth chapter (Chapter 1).
python audiobook.py frankenstein_full.txt --chapter 6 --preview 100 --voice af_heart --format mp3
python audiobook.py frankenstein_full.txt --chapter 6 --preview 100 --voice bm_george --format mp3
python audiobook.py frankenstein_full.txt --chapter 6 --preview 100 --engine pocket --voice alba --format mp3
python audiobook.py frankenstein_full.txt --chapter 6 --preview 100 --engine pocket --voice marius --format mp3
```

Previews end at a nearby sentence boundary when possible, rather than cutting prose mid-sentence. Preview filenames include the selected chapter, requested word count, engine and voice,
so comparing voices won't overwrite the other previews. `--preview` without
a number uses 120 words. `--inspect` shows chapter indices and word counts
without loading a model.

### Build an audiobook

```sh
python audiobook.py book.epub --voice bm_george
python audiobook.py book.epub --engine pocket --voice marius --out out_pocket
python audiobook.py book.txt --voice af_heart,af_bella
python audiobook.py book.txt --speed 0.95 --paragraph-pause 0.6
python audiobook.py book.txt --format mp3 --split
python audiobook.py book.txt --format wav --split
python audiobook.py book.txt --chapter 3 --format mp3
```

Kokoro supports equal-weight blends of comma-separated built-in voices (use
voices of the same language). Pocket uses a single voice. See the
[Kokoro voice catalog](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)
and [Pocket voice documentation](https://github.com/kyutai-labs/pocket-tts)
for more voice and language information.

### Replace a chapter

Use the original book command with the same source, narrator, runtime, output
folder, format and bitrate. Keep the local book, its sync JSON and its render
cache. A compact cache works. Check the index with `--inspect` because the
preface may count as a chapter.

```sh
./render_book.sh book.epub --regen-chapter 3
```

Listen to the WAV printed under `out/previews/`. The published book stays
unchanged. Running the command again resumes an interrupted preview or makes
a fresh take if the preview finished. The new preview replaces the previous
WAV. With compact caching, Audio-Star also reclaims the superseded take's
recoverable WAVs and keeps its tokens. To try a chapter-specific spelling,
add `--chapter-pronunciations fixes.json` to the preview command. Use the
[pronunciation dictionary format](#custom-pronunciations) below. The original
text stays intact and the cache saves the rules with the take.

When the latest take sounds right, publish it locally with this command.

```sh
./render_book.sh book.epub --accept-chapter 3
```

Acceptance reuses the preview and the other chapters' cached narration. It
can take time to decode retained tokens and encode the combined M4B again.
It refreshes chapter markers, synchronized text, the enabled audit and any
existing read-along EPUB. Split exports retain the other audio files' bytes.
Later full exports from this cache use the accepted take. Finish one chapter
at a time because a preview is tied to the exact edition you started with.
Add `--preflight` to either command to check readiness without rendering.
Copy the updated folder to Audiobookshelf separately if you host it elsewhere.

### Custom pronunciations

A book-specific pronunciation dictionary is an optional fallback for uncommon
names, archaic words and acronyms. Create a local JSON file such as
`pronunciations.json`:

```json
{
  "TUI": "T U I"
}
```

```sh
./render_book.sh book.epub --pronunciations pronunciations.json --preview
```

Replacements are case-sensitive, match whole words or phrases, and affect the
spoken text only. Experiment with spellings in previews for each engine.
`design_voice.py --pronunciations FILE` supports the same dictionary and
saves the exact synthesis text separately when a correction is applied.
Phonetic respelling can introduce unnatural syllable stresses or pauses even
when the pronunciation improves. Do not automatically apply a dictionary to
every render. Automatic pronunciation verification is not yet
implemented; transcription alone cannot reliably detect such errors.

## Audiobookshelf library

Point Audiobookshelf at **`out/library`** or transfer its contents to the
server's book library. The launcher adds `library/` under any `--out` root.
Follow the [Audiobookshelf book folder conventions](https://audiobookshelf.org/docs/documentation/libraries/book-library/directory-structure/).
Only finished books belong in the scanned directory.

```text
out/
  library/
    Frankenstein/
      Frankenstein.m4b
      Frankenstein.epub
      Frankenstein.m4b.sync.json
      Frankenstein.m4b.vtt
      metadata.opf
      cover.jpg
  previews/
  reports/
```

New books get one folder named for the title. To group by author instead,
add `--library-layout author` to a single book, a batch or `organize_book.py`.
This creates `Author/Title/` or `Author/Series/2 - Title/` when series data
is available. Missing authors use `Unknown Author` in that layout.

```sh
./render_book.sh book.epub
./render_book.sh --batch "Books" --library-layout author
```

Without an explicit layout, Audio-Star checks for a previous synchronized
export under the author before creating a new title folder. Existing books
stay in place. Use `--library-layout title` to request the title path
explicitly. If two authors have books with the same title, use the author
layout or separate output roots. Audio-Star refuses conflicting destinations.

EPUB input includes a byte-for-byte copy of the source. Cover JPEGs are
included when available. The OPF carries title and available author, date,
publisher, ISBN, language, subject, description and series metadata in
both layouts. Calibre series fields and explicitly marked
EPUB 3 series are recognized. Use `--title`, `--author`, `--series` and
`--series-number` for overrides.
Split audio tracks go directly in the title folder. Previews and single
chapters stay in `previews/`, audit reports in `reports/`.

New book directories appear in one rename after validation. Keep the
output parent and library on the same filesystem. Re-exporting the same
source with the same synthesis settings, sync index and track layout
can update a folder while preserving unrelated files. Use a different
`--out` for alternate narrators, formats, imports or editions. Pass
`--no-library` for the previous flat output. Library layout does not
change the synthesis cache.

To import an earlier combined M4B, keep the matching `.m4b.sync.json` and
`.m4b.vtt` beside it and supply the exact source EPUB or TXT.

```sh
.venv/bin/python organize_book.py "out/old_book.m4b" "/path/to/book.epub"
```

The importer verifies both hashes, the container and chapter markers,
updates the relative links and checks all cues. It creates a new library
copy with no audio encoding and leaves the originals and audit report in place.

## Render a folder

Put the books you want in one folder. Check the queue with the first command
and start it with the second. Add the same `--profile NAME` to both commands
to choose a narrator and runtime for the whole batch.

```sh
./render_book.sh --batch "$HOME/Downloads/Audiobooks" --preflight
./render_book.sh --batch "$HOME/Downloads/Audiobooks"
```

Audio-Star reads the folder once, in case-insensitive filename order. It
leaves inputs in place. Only top-level EPUB and TXT files are included.
Hidden files, symlinks, `*.readalong.epub` and the selected voice transcript
are excluded. Keep unrelated text files elsewhere. For a specific order,
prefix new books with `01`, `02` and so on **before** starting them.

Every run checks the queue before loading a speech model. The disk estimate
allows for all pending books retaining their caches. On supported hardware
the time estimate includes an uncached audit if enabled and excludes setup
and export. Each book finishes in a separate process before the next starts.
Add `--cooldown 60` to wait one minute between renders.

**To resume**, press Ctrl+C to stop the queue and repeat the command later.
You can move an unfinished book into the folder. Keep its filename, contents,
profile, render settings and cache location unchanged. Verified outputs are
skipped, including books completed individually. Batches use synchronized
text to check the source, audio and companion files. An older sync index
may lack export details such as bitrate. Use another `--out` for a new edition.

**For overnight runs**, the queue continues past individual failed imports
or renders by default. Three consecutive render failures stop the run.
Conflicting local destinations and insufficient combined disk space block
the queue. Use `--fail-fast` to stop on any failed book.
Any failure gives a nonzero exit code.
Check the terminal summary or `out/reports/batch-*.json` for results and
audit flags. A preflight-only check leaves no report.

## Preflight

The launcher checks each job before synthesis. Add `--preflight` to stop
after the checks. Use the exact options planned for the render, including
any migration flags. `--inspect` still lists chapter numbers and word counts.

- The report estimates audio length, audio size, additional disk space on
  each volume and remaining FP32 staged Qwen time on the GTX 1080 Ti. Estimates use 170 WPM,
  short GTX 1080 Ti trials and the proportion of checkpointed segments.
  Audit time is a separate uncached estimate. Model downloads and unrelated
  disk activity are excluded.
- Insufficient estimated space, conflicting output and concurrent local
  jobs using the same cache or book destination stop before synthesis.
  Low available CUDA memory produces a warning. Memory usage can change.
- Language checks compare EPUB metadata with common words sampled from the
  text in English, German, French, Spanish and Italian. Detection is approximate.
  If the default Qwen English profile appears mismatched, check the source
  and specify the intended language explicitly, e.g. `--lang German`.
- Likely copyright pages, indexes, footnotes and unusually short chapters
  are flagged for review. These checks do not change the narration text.

## Output and resume

M4B is the preferred format for long audiobooks: one portable file with a
single playback/resume position and chapter navigation. Chapter markers are embedded
for compatible players (VLC, Apple Books, Audiobookshelf, BookPlayer, Smart
Audiobook Player, etc.). MP3 split mode provides one numbered track per chapter
in a book-specific output directory; use it for players without M4B support.
WAV split mode can be used without FFmpeg at default speed. Combined WAV may
exceed the format's 4 GB limit on very long books.

EPUB title, author and declared cover art are automatically carried to M4B or
MP3. Embedded cover JPEGs are bounded to 1600 pixels and the M4B is explicitly
marked as an audiobook. Use `--cover` for TXT books or to replace the original
cover; `--no-cover` disables it. If an EPUB cover cannot be decoded, the book
still renders with no cover. Optional narrated EPUBs reuse the embedded cover.

Render files are stored temporarily under
`<cache-dir>/_chapters_<book-name>/<settings-hash>/`. The low-level CLI
defaults to the output directory; `render_book.sh` uses the separate hidden
project cache. If interrupted, run the same
command again. With staged Qwen, already-generated token checkpoints skip the
talker; fully decoded segments and chapters skip both models. The token pass
runs across the selected book before audio decoding begins, so chapter WAVs
are assembled only after decoding. Invalid or truncated checkpoints are
regenerated as necessary. Old-version caches are not reused because
their synthesis settings are unknown.

Each stage counts completed segments across the book and shows restored,
new and remaining work. ETAs use fresh work after the first segment. A CUDA
out-of-memory error reloads the active model and retries that segment once.
If it fails again, free GPU memory and repeat the original command. Changing
the runtime, model, voice or chunking creates a different cache.

Audio, requested companions and audit reports are staged before publication.
Compressed output is probed and decoded through the end. Interrupted or
failed renders retain checkpoints. An audit marked for review keeps the WAVs
for listening even if cleanup was requested.

- The audio.cpp profile retains WAV checkpoints. Staged Qwen enables `--compact-cache`. New staged jobs retain settings,
  tokens and transcripts. Only chapters with complete, valid WAVs and token
  checkpoints are eligible for WAV removal. Old unmarked caches and imported
  audio without tokens are preserved. Peak disk use still includes all WAVs.
- `--keep-cache` retains all audio for this run. Use it on the same command
  after compaction to rebuild WAVs from tokens. If all tokens are valid,
  the talker is skipped. Add `--out` for a separate export.
- `--cached-only` requires complete chapter WAVs and always retains them.
  Changing bitrate, cover or format does not change the synthesis key.
- `--no-keep-cache` removes this job's whole cache including tokens after
  verified success without review flags. This is also the low-level CLI
  default when no retention option is selected.

**Continuing a render started with the old CPU-decoder launcher:** either
rerun the original command with `--qwen-decoder cpu`, or opt in to reusing
the old audio with the new staged renderer:

```sh
./render_book.sh book.epub --reuse-cpu-cache --cache-status
./render_book.sh book.epub --reuse-cpu-cache
```

The import requires an exact match for the source book, model/version, voice,
text conditioning, precision and other synthesis settings except decoder
placement. Completed valid WAVs are hard-linked when possible, or copied, into
the staged cache; the original files are never edited and remain a fallback.
Partial WAVs are not imported. Resume the staged run with the same command;
new books need no migration flag. For older completed books, use
`--qwen-decoder cpu --cached-only` to re-export their original cache.

TXT headings beginning with Chapter, Part, Book, or Letter followed by an Arabic
or Roman numeral are recognized. Explicit Project Gutenberg header/footer
markers and marked EPUB boilerplate, page numbers and generic illustration
placeholders are removed from narration. EPUB chapter order comes from its
spine and in-document TOC anchors where available. Legacy EPUB files that
declare HTML rather than XHTML resources are also supported; page-based
editions without a table of contents retain page-based navigation. DRM-protected
files and scanned PDFs are not supported; convert readable documents to TXT
or EPUB first.

## Synchronized text for an interactive reader

The recommended distribution is an ordinary chaptered M4B plus independent
companion files, rather than embedding text in a proprietary audio metadata
field. A normal audiobook player only needs the M4B. The quality launcher
automatically exports:

```text
Book.m4b                 # conventional audiobook
Book.m4b.sync.json       # versioned Audio-Star text/timing companion
Book.m4b.vtt             # standard WebVTT timed text
```

The JSON (`schema: audio-star.sync`, `version: 1`) contains title, author,
source filename and hash, relative audio and WebVTT links, audio hashes,
chapter text, stable chapter/segment IDs, and start/end timestamps in
milliseconds on both the whole-book and per-file timelines. The text retains
the original extracted book words, not the uncertain Whisper transcript or
phonetic respelling; `spoken_text` is supplied separately when a pronunciation
override differs. Split exports use a separate `Book.mp3.split.sync.json`
and a WebVTT file for each chapter track. Paths are relative so the complete
bundle can be moved together.

The timestamps are derived from the actual rendered segment durations,
including intentional pauses between segments. This is segment-level, not
word-level alignment. If only chapter-level audio remains, the companion
explicitly indicates that fallback. An interactive player can find the
current segment, retrieve previously heard text for an AI assistant, and use
the ending timestamps to avoid spoilers. Word-level highlighting or strict
within-segment spoiler prevention would require a later alignment pass;
the existing audiobook need not be re-synthesized.

[WebVTT](https://www.w3.org/TR/webvtt/) is the interoperable timed-text format.
The JSON is an application-specific companion, not a claim of EPUB or Readium
manifest compliance. Book text remains local during generation; only share it
with an assistant service if the reader explicitly chooses that behavior.

### EPUB read-along export

[EPUB 3.3 Media Overlays](https://www.w3.org/TR/epub-33/#sec-media-overlays)
are a standardized single-file ebook/audio package. Add an optional export:

```sh
./render_book.sh book.epub --readalong-epub
# Or package an existing M4B and companion file, with no TTS or ASR:
python export_readalong.py out/book.m4b.sync.json
```

The generated `book.readalong.epub` contains a reflowable version of the
extracted book text, embedded AAC (stream-copied from the M4B without quality
loss), chapter navigation and SMIL media overlays. It preserves the existing
audio timing and supports segment-level read-along highlighting in compatible
readers such as Thorium. It does not recreate the source EPUB's original
layout, illustrations or typography. Use `--readalong-language` (renderer) or
`--language` (standalone exporter) for a non-English publication. The M4B and
its companions remain available independently. The two-chapter sample export
was validated with [W3C EPUBCheck](https://www.w3.org/publishing/epubcheck/)
against EPUB 3.3 rules with no errors or warnings.

## Automatic text-integrity audit

The launcher and built-in Qwen profiles check for repeated audio, unusually
long pauses and volume outliers by default. The `*.checks.json` report
contains listening cues and counts of checked, skipped and flagged segments.
The default skips transcription, so omitted or incorrect words can go
undetected. Audio checks are advisory. File decoding, chapter, sync and
delivery checks still run independently. A replay flag preserves the WAVs
for review. Use `--no-audio-checks` to disable the acoustic-only pass.

For text comparison, add `--audit` to an ordinary render. It includes
the acoustic checks once. A profile can set `audio_checks = true` or
`audit = true` in its options. Existing saved jobs keep their pinned flags.
Use `--audit` to continue an older manually launched full audit or to
refresh its report when accepting a replacement chapter.

Install the optional verifier into a separate Python environment (the regular
`.venv` can be used if it already has Faster-Whisper):

```sh
python -m pip install -r requirements-audit.txt
```

For the low-level CLI, add `--audit` and
optionally `--audit-python /path/to/verification-venv/bin/python`. The TTS
model is released before Whisper runs. With `--offline`, the Whisper model
must already be cached for new transcriptions.

The default `--audit-device auto` runs standard Whisper transcription on CUDA
with INT8 weights and FP32 computation. If CUDA initialization or inference
fails, the verifier reports the problem and resumes on CPU. Linux users can
install compatible NVIDIA cuBLAS and cuDNN libraries in the audit environment.
The verifier checks its pip library directories automatically.

```sh
# Stop if CUDA verification fails instead of switching to CPU.
./render_book.sh "book.epub" --audit --audit-device cuda

# Reuse completed chapters and verify missing transcripts on CPU.
./render_book.sh "book.epub" --cached-only --audit --audit-device cpu
```

The audit device is independent of the synthesis device. Rerun the original
command to resume. Matching transcripts from either device, including older
CPU checkpoints, are reused for identical audio and Whisper settings.
Progress shows restored and new transcripts, segments checked and a
transcription ETA based on fresh work after model warm-up.

The `*.audit.json` report includes expected and recognized text, chapter-relative
start times, transcript device, cache status and a `pass`, `minor` or `review`
rating. In addition to comparing words, the verifier checks individual clips
of 4–90 seconds for near-duplicate two-second audio patterns. If Whisper
collapses a repeated phrase, this check can still flag it. The two offsets
in `possible_replay` are relative to the segment start. The check can miss
short, differently delivered or cross-segment repeats. Listen to flagged
passages before making corrections. Verification leaves the audio untouched
and cannot certify pronunciation or acting quality.

The report also includes `listening_warnings` with chapter-relative times.
The verifier checks 3–90 second clips for internal pauses of at least three
seconds below −55 dBFS, using 100 ms windows. With five or more eligible
clips it also flags levels at least 10 dB above or below the book median,
using each clip's 90th percentile RMS level. These are listening cues.
A dramatic pause or a whisper may be intentional. They do not change
transcript scores, trigger retries or affect cache cleanup.

### Check an already delivered book

Use a local or mounted copy of the combined M4B and its matching
`.m4b.sync.json` in the same folder. No original EPUB, render cache or
Qwen environment is needed. Start with the suspect chapter if known.

```sh
./render_book.sh --audit-book "Book.m4b" --chapter 3
./render_book.sh --audit-book "Book.m4b"
```

The command checks the audio hash and cue boundaries, uses the synchronized
spoken text including pronunciation substitutions and reads the encoded
audio with FFmpeg. It runs offline using CUDA by default. Use `--device cpu`
for CPU only or `--language en` for known English. The launcher looks for
`.venv-audit`, then `.venv`. With an activated audit environment you can
also run `python audit_book.py "Book.m4b"`.

Temporary clips need about 115 MB per audio hour selected. Matching
transcripts are reused under `.cache/finished-book-audits/`. Reports go
to a fresh directory in `out/reports/`. Both contain private book text.
The diagnostic leaves the book and delivery queue alone. Compressed audio
can give slightly different recognition results from the original WAVs.
