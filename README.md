# Audio-Star

[![tests](https://github.com/Kleebz/audio-star/actions/workflows/tests.yml/badge.svg)](https://github.com/Kleebz/audio-star/actions/workflows/tests.yml)

Turn an EPUB or TXT file into a chaptered audiobook on your computer.
Listen to a preview, pick a narrator and resume a long book whenever you
like. After the initial model downloads, narration runs locally.

[Listen to a Kokoro sample](samples/demo_bella.mp3) · [Read the sample text](samples/demo.txt)

## Choose where to start

- **First audiobook** · Follow the [CPU setup](#install) below. No GPU required.
- **Qwen via audio.cpp** · [Set up the offline Vulkan profile](docs/INSTALL.md#qwen-via-audiocpp) and try `./render_book.sh --profile audio-cpp "book.epub" --preview 150`. [Promote it locally](docs/ENVIRONMENTS.md#candidate-and-rollback) to use `./render_book.sh "book.epub"`.
- **Resume an older Faster-Qwen book** · Use `./render_book.sh --fast "book.epub"` with the original options.
- **Check narration** · Qwen checks replay, silence and levels. [Add Whisper or check a finished M4B](docs/USAGE.md#automatic-text-integrity-audit).
- **Keep jobs on the same version** · [Save a job, compare a candidate and roll back](docs/ENVIRONMENTS.md).
- **Compare performance** · [Use isolated sample trials](docs/VALIDATION.md#isolated-timing-and-listening-trials).
- **Use a recorded voice** · [Choose a reference, audition it and reuse it](docs/VOICE_CLONING.md).
- **Different GPU or model** · See [hardware profiles](docs/HARDWARE.md) or
  [ask a coding agent](#set-up-with-a-coding-agent).

## Install

For this example you'll need Git, Python 3.11 or 3.12, and FFmpeg with
`ffprobe` on your PATH. It uses Kokoro with an English voice on the CPU.

```sh
git clone https://github.com/Kleebz/audio-star.git
cd audio-star
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, replace the last two commands with `py -3.12 -m venv .venv`
and `.venv\Scripts\activate` in Command Prompt. Use `python3.11` or
`py -3.11` if you have Python 3.11.

Install the speech engine in the activated environment. On macOS use
`python -m pip install torch` for the first command.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For other setups, see [Faster-Qwen on NVIDIA](docs/INSTALL.md#faster-qwen-on-the-gtx-1080-ti)
and the [engine installation guide](docs/INSTALL.md).

## Listen to your first book

Start with the included short passage. The first run allows model and voice
downloads with `--no-offline`. Look in `out/previews/` for the audio.

```sh
python audiobook.py --profile kokoro-cpu samples/narration_prose.txt --preview 120 --no-offline
```

Replace `"book.epub"` with your own file path. Keep the quotes if it
contains spaces. Check the chapter list and preview a passage before
running the last command to generate the whole book.

```sh
python audiobook.py --profile kokoro-cpu "book.epub" --inspect
python audiobook.py --profile kokoro-cpu "book.epub" --chapter 1 --preview 150
python audiobook.py --profile kokoro-cpu "book.epub"
```

If the first section is a preface, choose the chapter number from
`--inspect`. For a plain text file, use `"book.txt"` in the same commands.

**To pause**, press Ctrl+C. **To resume**, repeat the same command with
the same book, voice and profile. Completed checkpoints are reused.

**For several books**, put the EPUB or TXT files in one folder and run
`python audiobook.py --profile kokoro-cpu --batch "Books"`. The
[batch queue](docs/USAGE.md#render-a-folder) runs one book at a time in
filename order. Add `--preflight` to check the queue without rendering.

## Find your audio

The launcher and included profiles save a single M4B with chapter markers
under `out/library/Title/`. Add `--library-layout author` to group books
by author and series. Open the M4B in an audiobook player or copy the
whole book folder into your
[Audiobookshelf library](docs/USAGE.md#audiobookshelf-library).

Keep the companion JSON and VTT files with the audio for synchronized text.
Local reports go to `out/reports/` and can contain excerpts from your book.

## Useful commands

Both help screens work before you install the speech engine.

```sh
python audiobook.py --help
python audiobook.py --help-all
python audiobook.py --list-profiles
python audiobook.py --doctor
```

Add these options to the same command you use for a book.

| Option | What it does |
| --- | --- |
| `--preflight` | Check the book, disk space and settings before rendering |
| `--cache-status` | See how much work you can resume |
| `--out "my-books"` | Choose a different output folder |
| `--regen-chapter 3` | Listen to a new take of chapter 3 |
| `--accept-chapter 3` | Rebuild the book with the take you approved |

See the [usage guide](docs/USAGE.md), [full command reference](docs/CLI.md)
or [troubleshooting guide](docs/TROUBLESHOOTING.md).

## Set up with a coding agent

Open this repository in your coding agent and paste this request.

> Read AGENTS.md. Inspect my hardware and recommend a local narration
> profile. Set it up in an isolated environment and check with me before
> large downloads. Generate a short listening sample and give me the exact
> command for my first book. Leave my existing books and caches untouched.

Contributors can [add a model](docs/ADDING_A_MODEL.md),
[validate a profile](docs/VALIDATION.md) or review
[benchmarks and listening notes](BENCHMARKS.md).

## License

Audio-Star code uses the [MIT license](LICENSE). Speech models, voices
and books have their own terms. See [credits and licenses](docs/INSTALL.md#credits-and-license).
