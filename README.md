# audio-star

[![tests](https://github.com/Kleebz/audio-star/actions/workflows/tests.yml/badge.svg)](https://github.com/Kleebz/audio-star/actions/workflows/tests.yml)

Generate chaptered audiobooks from TXT and EPUB books on your own computer. No
subscription, character credits, or cloud synthesis. Choose a narrator, audition
a short passage, and render a book to M4B, MP3 or WAV for your preferred audiobook
player.

For a compact CLI cheat sheet and agent instructions, see [AGENTS.md](AGENTS.md).
For planned full-book improvements, see [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Start on your computer

Use Python 3.11 or 3.12. From a fresh checkout you can inspect hardware,
the active environment and cached model files without downloading anything.

```sh
python3 audiobook.py --doctor
```

Choose a [hardware profile](docs/HARDWARE.md) and follow its
[installation steps](#install). The Bash launcher and the Python CLI both
accept profiles. For example, after installing Kokoro in `.venv`, try a
short CPU render before starting a book.

```sh
python3 audiobook.py --profile kokoro-cpu --doctor
python3 audiobook.py --profile kokoro-cpu --validate --no-offline
python3 audiobook.py --profile kokoro-cpu "book.epub"
```

The first validation can download model files. For a pipeline check without
weights, install `requirements-base.txt` in `.venv`, install FFmpeg and run
`python3 audiobook.py --profile adapter-example --validate`. The sample
uses a test tone. On Windows substitute `python` or `py -3.12` for `python3`.

### Set up with a coding agent

> Read AGENTS.md and docs/HARDWARE.md. Run the JSON doctor and inspect my
> available hardware. Recommend a supported engine for local audiobook
> quality. Keep any changes in a local profile and isolated environment.
> Check with me before large downloads. If the model needs an adapter,
> follow docs/ADDING_A_MODEL.md. Validate the bundled test book, then
> provide a short listening sample and my exact render command. Report
> the actual device, limitations and test results. Leave my books and
> existing caches untouched.

See [model integration](docs/ADDING_A_MODEL.md), [validation and evidence](docs/VALIDATION.md),
[tuning](docs/OPTIMIZATION.md) and [troubleshooting](docs/TROUBLESHOOTING.md).

## Quality-first full-book workflow

After installing the Qwen and audit environments below, use the quality-profile
launcher on Linux (the selected synthetic narrator is bundled):

```sh
./render_book.sh book.epub
```

It uses Faster-Qwen with Qwen3-TTS 1.7B Base in FP32, separate GPU generation and
GPU waveform-decoding passes (only one model occupies VRAM at a time),
full-text conditioning per segment, natural speed, chapter-aware segments, local
speech verification, synchronized text companions, and 64 kbps AAC in a
single M4B with chapter markers.
The bundled narrator is `voices/american-literary.wav`; override it with
`--qwen-reference voices/another-narrator.wav`. The launcher assumes the Qwen
and verifier models are already cached; use `--no-offline` if downloads are needed.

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
Use `--no-audit` to skip transcription or `--no-sync-text` to omit timed text.
The low-level `audiobook.py` CLI also supports Kokoro, VoxCPM2 and Fish.

**Choosing a runtime** — Faster-Qwen took 28.7 seconds versus 63.6 seconds
for standard Qwen on two short passages using the same GTX 1080 Ti, voice
and FP32 model. See [benchmarks and listening notes](BENCHMARKS.md).
The library uses clean titles. Profile suffixes remain on caches, previews
and legacy flat exports.

```sh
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
heading punctuation. A mismatch stops the run before synthesis. The speech
audit later checks the recording against the extracted text.

Use `--preflight` for counts and warnings. Use `--import-report` alone to
print the excluded text, reasons and source documents as JSON without loading
models or writing files. Normal library renders save the same information in
`out/reports/*.import.json`. Reports may contain substantial excerpts, so keep
them local. Run `--inspect` to check chapter numbers after cleanup.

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

**Fresh installation for the GTX 1080 Ti**

Install FFmpeg including ffprobe, then create separate speech and audit
environments.

```sh
python3.12 -m venv .venv-qwen-fast
.venv-qwen-fast/bin/python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.venv-qwen-fast/bin/python -m pip install -r requirements-qwen-fast.txt
python3.12 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
./render_book.sh samples/book_pipeline_smoke.txt --no-offline
```

Standard Qwen uses different Python packages. For `--no-fast` or legacy
cache migration, install its environment separately.

```sh
python3.12 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.venv-qwen/bin/python -m pip install -r requirements-qwen.txt
```

For a different GPU or CPU-only setup, choose a matching PyTorch build.
CPU-only renders use standard Qwen with `--device cpu --qwen-decoder cpu`.

### Release validation on the GTX 1080 Ti

- Staged FP32 GPU generation and decoding verified with the bundled two-chapter
  smoke input, both segments passing the local speech audit. On the same saved
  tokens, standalone FP32 GPU decoding took 1.4 seconds versus 30.3 seconds on
  CPU for 16.8 seconds of speech, with identical sample counts and waveform
  correlation above 0.99999998 relative to the saved PCM. This measures only
  decoding, not the total speedup of a full audiobook.
- Real Qwen FP32 synthesis of a 372-word, two-chapter local validation anthology
  containing the complete narrative prose of Beatrix Potter's *The Story of
  Miss Moppet* and *The Story of a Fierce Bad Rabbit* (Project Gutenberg
  [14848](https://www.gutenberg.org/ebooks/14848) and
  [45265](https://www.gutenberg.org/ebooks/45265)).
- Deliberate interruption after chapter 1, then successful restart; the
  completed chapter's content hash and modification time remained unchanged.
- Five synthesized segments audited: four exact normalized text matches,
  one minor recognition disagreement, no substantial discrepancies.
- M4B title/author, cover, audiobook media-type flag, two chapter markers and
  synchronized text verified; MP3 split export and narrated EPUB packaging
  reused the same recordings. EPUBCheck 5.3.0 reported zero errors/warnings.
- The entire supplied 74,952-word *Frankenstein* source was exercised with a
  model-free test waveform: all 29 sections and 1,034 segments were retained
  in the M4B and text index, and re-exported without synthesis. This tests
  novel-scale pipeline structure, not full-length neural narration quality.

## Narration engines

| Engine | Best for | Hardware | Default voice |
|---|---|---|---|
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Fast, clear narration; ~330 MB of model weights | CPU or compatible NVIDIA GPU | `af_heart` |
| [Qwen3-TTS 1.7B CustomVoice](https://github.com/QwenLM/Qwen3-TTS) | Quality-first, expressive acting and natural-language style direction | CPU or GPU; optional CPU decoder offload | `Ryan` |
| [Fish Audio S2 Pro](https://huggingface.co/fishaudio/s2-pro) | Expressive 4.4B-class model, reference narrator, native 44.1 kHz | Local audio.cpp (Vulkan/CUDA/CPU) | Reference WAV + transcript |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Expressive 2B model, custom/reference voices, native 48 kHz output | CPU or compatible NVIDIA GPU | Reference WAV |
| [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) | An alternative set of natural-sounding voices and conversational prosody | CPU, optional experimental CUDA | `alba` |

Kokoro is the original/default engine. Pocket TTS, Qwen3-TTS, VoxCPM2 and Fish S2 Pro are optional
engines, not paid services. All generate audio locally after the initial model
and voice downloads. **Qwen3-TTS 1.7B is the quality-first choice to try** when
emotional delivery, dialogue and natural prosody matter more than generation
speed. Quality varies by voice, text and language; no engine is guaranteed to
match a premium cloud narrator. Audition the same passage before starting a
long book.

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

## Install

Use Python **3.11 or 3.12** for a compatible environment. FFmpeg must be on PATH
for M4B or MP3 output (and pitch-preserving speed changes with Pocket/Qwen/Vox/Fish).
On Linux or macOS:

```sh
git clone https://github.com/Kleebz/audio-star.git
cd audio-star
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows, use `py -3.12 -m venv .venv` and
`.venv\Scripts\activate` instead; install FFmpeg with
`winget install ffmpeg` if needed.

### CPU-only (both engines)

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-pocket.txt
```

On macOS install PyTorch from the default PyPI index instead. You can omit either
engine's requirements file if you only want one. No separate espeak-ng install
is needed for the standard English Kokoro setup.

### NVIDIA GPU

Install the PyTorch build recommended for your card from the
[PyTorch installation page](https://pytorch.org/get-started/locally/), then the
engine packages:

```sh
pip install -r requirements.txt -r requirements-pocket.txt
```

**GTX 1080 Ti / Pascal:** current CUDA 13 builds do not support Pascal.
The following legacy CUDA 12.6 build is verified on a GTX 1080 Ti with
driver 580.196.11 and Python 3.12:

```sh
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt -r requirements-pocket.txt
```

See the [PyTorch CUDA 12.6 support notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).
Audio-star's automatic device selection checks that an actual CUDA kernel
can execute before using the GPU for Kokoro. Pocket defaults to CPU; explicitly pass `--device cuda` to try GPU inference.
Pocket GPU synthesis is experimental but has been tested on the GTX 1080 Ti.

### Qwen3-TTS (expressive narration)

Qwen uses its own pinned Transformers version. Install it in a **separate
Python 3.12 environment** to avoid dependency conflicts and keep Kokoro/Pocket
working. On this project's GTX 1080 Ti the following legacy build is tested:

```sh
python3.12 -m venv .venv-qwen
source .venv-qwen/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-qwen.txt
```

Use the matching CPU wheels for CPU-only systems, or a compatible PyTorch/CUDA
build for newer GPUs. No FlashAttention is required. Qwen may print a warning
if SoX is absent; it is not needed for the preset-voice synthesis used here.
The 1.7B CustomVoice checkpoint and speech tokenizer download is about 4.3 GB.

Qwen supports full natural-language delivery instructions independently of the
spoken text. Its default direction requests expressive but restrained audiobook
narration, including natural dialogue. Ryan and Aiden are its native English
presets; the other multilingual presets can also speak English.

```sh
# Audition the same dialogue with different voices and acting directions.
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Ryan --format mp3
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Aiden --format mp3
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Ryan --format mp3 --style "Read like a suspense novel: warm relief at first, then quiet unease, with nuanced dialogue."

# Full-precision alternative: GPU speech generation, CPU waveform decoding.
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Ryan --device cuda --qwen-dtype float32 --qwen-decoder cpu --format mp3
```

The 1080 Ti has no native BF16 or tensor cores. Auto precision uses FP16 on
memory-constrained older GPUs, BF16 on Ampere or newer GPUs, and FP32 on CPU.
FP32 GPU generation **was verified on a GTX 1080 Ti** initially by keeping the
separate speech decoder on CPU. The quality launcher now uses
`--qwen-decoder staged`, which checkpoints the generated codec tokens, releases
the talker, and loads the separate speech decoder on the GPU. This retains the
same generation/prompt settings and reference-context trimming. Either pass
can be interrupted and resumed without repeating completed work. The previous
`--qwen-decoder cpu` workflow remains available. Precision is not a
guarantee of better-sounding narration; compare actual results.
Qwen preview names include a short fingerprint of style, precision, decoder
location, text-conditioning mode and speed so different auditions do not
overwrite each other. If a reference voice sounds rushed, audition the Base
incremental text-conditioning mode or use a modest speed adjustment. Qwen,
Pocket and Vox preserve pitch during speed changes using FFmpeg atempo.
Rubber Band was rejected after listening tests revealed robotic artifacts.

### Design your own audiobook narrator

Using the Qwen environment above, generate a brand-new synthetic narrator from a
description. Repeat `--candidate NAME=DESCRIPTION` to compare different voices
without reloading the model.

```sh
python design_voice.py samples/expressive.txt --candidate "warm-british=A warm mature male audiobook narrator, clear British English, natural pacing and nuanced emotions" --device cuda --dtype float32 --qwen-decoder cpu
```

The audition tool saves a lossless WAV, the exact input transcript and a style
description in `out_voice_design/`. Verify that the recording matches the
transcript before using it as a reference.

Qwen VoiceDesign generates a new identity per call, which is not ideal for a
whole book. To reuse a selected synthetic voice, Audio-Star can load the
separate Qwen3-TTS 1.7B Base checkpoint and condition each segment on the same
reference audio/text. Use your own or explicitly consented voice recordings
only; the synthetic candidates generated above are suitable references.
Base reference mode carries the voice and delivery of the recording instead
of accepting a preset speaker or free-form `--style` instruction.

```sh
python audiobook.py book.epub --engine qwen --qwen-reference out_voice_design/warm-british.wav --device cuda --qwen-dtype float32 --qwen-decoder cpu --preview
```

The reference transcript defaults to the same-name `.txt` file; override
with `--qwen-reference-text` if necessary. VoiceDesign and Base are separate
checkpoints (~4.3 GB each); they are loaded in separate runs rather than
occupying VRAM together.

### VoxCPM2 (native 48 kHz)

VoxCPM2 has a different dependency set. Use another isolated Python 3.12
environment (the shown CUDA 12.6 build works on the GTX 1080 Ti):

```sh
python3.12 -m venv .venv-vox
source .venv-vox/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-vox.txt
python design_voice.py samples/expressive.txt --engine vox --candidate "warm-vox=A warm mature male narrator, understated, natural dialogue and suspense" --device cuda --dtype float16
```

The native 48 kHz audition was verified on this GTX 1080 Ti in FP16.
VoxCPM2 is trained in BF16, but Pascal GPUs require a compatible runtime
precision. The FP16 result keeps the full 2B model. To render a book with
a consistent reference voice, pass its WAV using `--voice`; optional
`--style` can steer delivery in addition to the voice identity:

```sh
python audiobook.py book.epub --engine vox --voice out_voice_design/warm-vox.wav --style "Natural audiobook narration, expressive and restrained" --device cuda --vox-dtype float16 --preview --format wav
```

VoxCPM2 detects language automatically, and its native sample rate is preserved
in audiobook chapter caches and output. Prefer WAV for lossless auditions.

For narration with a fixed voice, providing the reference transcript can
improve the clone's cadence and naturalness (continuation conditioning):

```sh
python audiobook.py book.epub --engine vox --voice voices/narrator.wav --vox-reference-text voices/narrator.txt --device cuda --vox-dtype float16
```

Use the same WAV and transcript for Qwen Base, VoxCPM2 and Fish when
comparing them. Store selected references and their exact transcripts in
`voices/`, rather than relying on temporary audition files. The bundled
synthetic reference is tracked; additional personal voice files are ignored.
Vox's audio-only reference mode supports explicit `--style`; transcript
continuation mode instead uses the reference delivery.

### Fish Audio S2 Pro (experimental audiobook backend)

Fish S2 Pro runs through the independent local
[audio.cpp runtime](https://github.com/0xShug0/audio.cpp). The Q8 GGUF model and
portable Vulkan Linux build from release v0.9.8 work on the GTX 1080 Ti. A
portable build avoids CPU instruction-set incompatibilities on older systems.
Download the executable from the official release and the corresponding
[Fish S2 Pro GGUF package](https://huggingface.co/audio-cpp/audio.cpp-gguf).
The model weights are approximately 6.3 GB; they are not distributed with
Audio-Star, and their upstream research/noncommercial license applies.

After installation, Audio-Star can detect the local portable runtime at
`.cache/audiocpp-portable/audiocpp_cli` and a Q8 model already in the Hugging Face
cache (including a custom HF_HOME/HF_HUB_CACHE). Otherwise supply explicit
`--audiocpp` and `--fish-model` paths.

```sh
python audiobook.py book.epub --engine fish --voice path/to/narrator.wav --fish-backend vulkan --continuous-context --preview --format wav
```

The optional `--fish-reference-text` points to the exact transcript of the
reference WAV; otherwise the same-name TXT is used. A fixed seed (342) is used
by default for reproducibility. Fish accepts optional free-form style tags
via `--style`, but the default is natural, unmodified narration. The native
44.1 kHz sample rate is retained, and the codec decodes in bounded windows
to reduce peak VRAM. Completed segments are cached and assembled just like
with the other audiobook engines. The CLI currently loads the local model
per uncached segment; no cloud service is involved.

The first synthesis downloads the corresponding model and voice files to your
Hugging Face cache, plus Kokoro's English linguistic resources if needed.
Subsequent generation uses the cached assets. Pass `--offline` to avoid
Hugging Face network checks after the required model and voice are cached.

## Quick start

```sh
python audiobook.py frankenstein_short.txt
python audiobook.py frankenstein_short.txt --engine pocket
```

Each creates `out/frankenstein_short.m4b`, with chapter markers. To preserve
both full-book renders, use different `--out` directories. The included
`frankenstein_full.txt` is a public-domain full-length test book.

### Audition a narrator before committing hours of audio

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

## CLI reference

| Flag | Default | Description |
|---|---|---|
| `input` | — | TXT or EPUB file |
| `--engine` | `kokoro` | `kokoro`, `pocket`, `qwen`, `vox`, `fish` or `adapter` |
| `--voice` | engine default | Built-in voice, Kokoro blend or Vox/Fish reference WAV |
| `--lang` | inferred | Kokoro language code; Pocket/Qwen default to English; Vox/Fish auto-detect |
| `--device` | `auto` | `auto`, `cpu` or `cuda` for built-ins (Pocket CUDA experimental). Adapters define their own devices. |
| `--style` | audiobook direction | Qwen preset, Vox or Fish: natural-language acting instruction |
| `--qwen-dtype` | `auto` | Qwen: `auto`, `float32`, `float16`, `bfloat16` |
| `--qwen-decoder` | `auto` (`staged` via launcher) | Qwen: `cpu`, simultaneous `cuda`, or separate `staged` GPU passes; auto offloads FP32 |
| `--reuse-cpu-cache` | off | Explicitly import matching CPU-decoded WAVs into a staged render without changing the source cache |
| `--qwen-reference` | — | Qwen Base: reference WAV for a consistent custom narrator |
| `--qwen-reference-text` | matching TXT | Exact reference transcript |
| `--qwen-base-text-mode` | `full` | Qwen Base: full or incremental (`streaming`) text conditioning; compare for pacing |
| `--vox-dtype` | `auto` | Vox: runtime precision (FP16 on Pascal for GPU) |
| `--vox-reference-text` | — | Vox: exact transcript for continuation conditioning |
| `--audiocpp` | auto-detect | Fish: local audio.cpp executable |
| `--fish-model` | auto-detect | Fish: local GGUF checkpoint |
| `--fish-backend` | `vulkan` | Fish: Vulkan, CUDA or CPU |
| `--fish-reference-text` | matching TXT | Fish: reference transcript |
| `--fish-seed` | 342 | Fish: sampling seed |
| `--speed` | 1.0 | Speech speed, 0.5–2.0 |
| `--paragraph-pause` | 0.45 | Added silence after paragraphs, seconds |
| `--sentence-pause` | 0.15 | Added silence at within-paragraph segment joins, seconds |
| `--chunk-chars` | engine-specific | 32–400 chars (Kokoro/Pocket), up to 800 Qwen/Vox/Fish; defaults 320/400/550/550/550 |
| `--continuous-context` | off | Group short adjacent paragraphs/heading within a segment for contextual delivery; experiment with Qwen/Vox |
| `--pronunciations` | — | JSON pronunciation overrides |
| `--audit` | off | Verify synthesized words locally using speech recognition |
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
| `--profile NAME` | optional | Select a named profile or explicit TOML file and runtime |
| `--doctor [--json]` | off | Inspect hardware and the selected Python environment |
| `--validate [--json]` | off | Exercise sample interruption, recovery and M4B export with a profile |
| `--adapter FILE`, `--adapter-model ID`, `--adapter-rate HZ` | off | Configure a trusted Python waveform adapter with `--engine adapter` |
| `--import-report` | off | Print the source verification summary and excluded text as JSON, then exit |
| `--offline` | off | Require cached model/voice assets |
| `--list-voices` | off | List common voice presets for selected engine |
| `--no-unwrap` | off | TXT: retain single line breaks (e.g. poetry) |
| `--format` | `m4b` | `m4b`, `mp3`, or `wav` |
| `--split` | off | Per-chapter files |
| `--bitrate KBPS` | 96 (64 via launcher) | Compressed audio bitrate |
| `--title`, `--author` | EPUB metadata / filename | Library metadata |
| `--cover PATH`, `--no-cover` | source EPUB cover | Specify an alternate local image, or omit cover art |
| `--fast` / `--no-fast` | off (on via launcher) | Use staged FP32 CUDA graphs or select standard Qwen |
| `--qwen-size` | `1.7b` | Select `1.7b` or `0.6b` for staged Base narration |
| `--compact-cache` | off (on via launcher) | Reclaim token-backed WAVs in new staged caches after verified success |
| `--keep-cache` | off | Keep speech tokens, chapter/segment WAVs and verifier checkpoints for other exports |
| `--cached-only` | off | Fail rather than synthesize if the required complete chapter cache is missing |
| `--cache-status` | off | Show reusable chapters, decoded segments and token-only checkpoints without rendering |
| `--preflight` | off | Check the input and estimate resources, then exit without rendering |
| `--library` / `--no-library` | off (on via launcher) | Organize finished books under `OUT/library` or use the legacy flat layout |
| `--series`, `--series-number` | EPUB metadata | Override series and numeric position in library mode |
| `--out` | `out` | Parent directory for exports |
| `--cache-dir PATH` | output dir (hidden project cache via launcher) | Working chapter/segment and audit cache directory |

## Audiobookshelf library

Point Audiobookshelf at **`out/library`** or transfer its contents to the
server's book library. The launcher adds `library/` under any `--out` root.
Follow the [Audiobookshelf book folder conventions](https://audiobookshelf.org/docs/documentation/libraries/book-library/directory-structure/).
Only finished books belong in the scanned directory.

```text
out/
  library/
    Mary Shelley/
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

EPUB input includes a byte-for-byte copy of the source. Cover JPEGs are
included when available. The OPF carries title and available author, date,
publisher, ISBN, language, subject, description and series metadata. Series
use `Author/Series/2 - Title`. Calibre series fields and explicitly marked
EPUB 3 series are recognized. Use `--title`, `--author`, `--series` and
`--series-number` for overrides. Missing authors use `Unknown Author`.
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

- The launcher enables `--compact-cache`. New staged jobs retain settings,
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

## Controlled model comparisons

Choose one synthetic or consented reference WAV with its matching TXT transcript
and reuse it for every candidate. The same source passage should be rendered
without pronunciation substitution, speed changes, or other mastering.

```sh
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine qwen --reference path/to/reference.wav --device cuda --dtype float32 --qwen-decoder cpu
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine vox --reference path/to/reference.wav --device cuda --dtype float16
```

The first passage is prose with uncommon vocabulary; the second tests dialogue,
emotion, and narrative transitions. Add `samples/model_eval_longer.txt` for
a longer comparison. Results remain at each model's native
sample rate, with only boundary cleanup, and include JSON run metadata.
Listening tests are essential: word-error estimates and average speech rate
do not measure expressiveness.

### Local listening-test results

On a GTX 1080 Ti, Qwen3-TTS 1.7B Base in FP32 (GPU talker, CPU decoder) was
preferred overall for expressive narration, particularly changes of emotion
within dialogue. VoxCPM2 in FP16 and Fish S2 Pro in Q8 Vulkan also produced
strong results and remain viable alternatives, not just speed-oriented
fallbacks. Qwen's pronunciation of the rare word *Genevese* was less convincing;
the hyphenated override corrected the sounds but made the delivery awkward.
This isolated issue is not sufficient to disqualify an otherwise strong model.

A subsequent complete 300-word letter from *Frankenstein* used the same
selected American narrator for both Qwen FP32 and VoxCPM2 continuation mode.
Both passed the local audit without substantial text discrepancies. Qwen's
natural pacing (about 171 WPM) and phrasing were preferred over Vox's
(about 152 WPM), particularly the timing of pauses. Qwen is therefore the
primary quality-first engine for this workflow; Vox and Fish remain available.

For future model releases, use these small retained benchmark inputs and the
bundled reference instead of keeping generated audition recordings. Evaluate
full chapters as well as short samples. Automated text checks are not a
substitute for listening to pronunciation and delivery.

For future model selection, consult external comparisons before running new
local auditions:

- [Hume's Voice Replication Leaderboard](https://www.hume.ai/blog/introducing-the-hume-voice-replication-leaderboard):
  blind human ratings of naturalness, audio quality and speaker identity,
  including Qwen3-TTS, VoxCPM2, Fish S2 Pro and Higgs TTS 3.
- [Community tts-bench scores](https://5uck1ess.github.io/tts-bench/scores.html):
  common prompts, automated quality and intelligibility scores, and listening
  samples. Its small prompt set does not establish long-form reliability.
- [Hugging Face Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard):
  standardized intelligibility and voice-cloning comparisons with audio samples.
- [HAW Hamburg long-form synthesis thesis](https://reposit.haw-hamburg.de/bitstream/20.500.12738/20211/1/BA_Automatisierung_der_KI-basierten_Generierung_laengerer_Audioinhalte.pdf):
  a small German-language comparison found fewer inter-segment loudness and
  voice-character changes with VoxCPM2 than Qwen3-TTS. Both exhibited issues
  on unsegmented long text.

External results are useful for shortlisting, but different reference voices,
precisions, runtimes and text lengths can change the ordering.

Two larger experimental candidates can also be auditioned using the
[audio.cpp](https://github.com/0xShug0/audio.cpp) local runtime and its
[GGUF packages](https://huggingface.co/audio-cpp/audio.cpp-gguf).
The portable Linux Vulkan build has been tested on a GTX 1080 Ti; the
nonportable build requires CPU instructions unavailable on some systems.
Fish Audio S2 Pro is also integrated into the audiobook renderer; Higgs TTS 3
remains a comparison backend due to observed long-form repetition.

```sh
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine fish --reference path/to/reference.wav --audiocpp path/to/audiocpp_cli --model path/to/fish-audio-s2-pro-q8_0.gguf --backend vulkan
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine higgs --reference path/to/reference.wav --audiocpp path/to/audiocpp_cli --model path/to/higgs-audio-v3-tts-4b-q8_0.gguf --backend cpu
```

These candidates' weights have upstream usage restrictions distinct from
Audio-Star's MIT code license; review the
[Fish Audio license](https://huggingface.co/fishaudio/s2-pro) and
[Higgs TTS 3 license](https://huggingface.co/bosonai/higgs-tts-3-4b)
before commercial use or redistribution.

## Automatic text-integrity audit

Install the optional verifier into a separate Python environment (the regular
`.venv` can be used if it already has Faster-Whisper):

```sh
python -m pip install -r requirements-audit.txt
```

The launcher enables `--audit`. For the low-level CLI, add `--audit` and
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
./render_book.sh book.epub --audit-device cuda

# Reuse completed chapters and verify missing transcripts on CPU.
./render_book.sh book.epub --cached-only --audit-device cpu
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

### Future optional multi-character narration

The single-narrator workflow remains the baseline. A future cast mode could
first identify dialogue and its speaker from the surrounding book context,
preserving the original words; then associate stable, synthetic reference
voices with character IDs. It should support subtle delivery changes with the
main narrator as well as separate character voices, use the narrator whenever
speaker attribution is uncertain, and retain the same chapter caching and audit
stages. This is deliberately separate from the initial full-book workflow;
unreliable speaker attribution or frequent voice switching can hurt listening
quality more than it helps.

## Tests

The model-free test suite covers text preparation, EPUB reading, paragraph
spacing, pronunciation dictionaries, malformed audio, resumable rendering,
chapter metadata, Qwen style routing and precision/decoder selection:

```sh
pip install -r requirements-dev.txt
pytest tests/ -v
```

The included `samples/demo_bella.mp3` is an original Kokoro sample.
Voice quality should be assessed through previews on your own text.

## Credits and license

Audio-star is a local audiobook wrapper, not a newly trained speech model.
Credit for speech synthesis goes to [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
by hexgrad, [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai and [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Qwen team, [VoxCPM2](https://github.com/OpenBMB/VoxCPM) by OpenBMB, and [Fish Audio](https://github.com/fishaudio/fish-speech) via [audio.cpp](https://github.com/0xShug0/audio.cpp).
Kokoro uses [Misaki](https://github.com/hexgrad/misaki) and espeak-ng for
pronunciation. Pocket voices and model weights carry their own upstream terms.
The sample book text (*Frankenstein*) is from Project Gutenberg.

Audio-star code is [MIT licensed](LICENSE).
