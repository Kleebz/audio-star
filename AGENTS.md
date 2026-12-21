# Audio-Star agent guide

Audio-Star renders local EPUB and UTF-8 TXT files as chaptered audiobooks.
Work from the repository root. Quote book paths. Start with the section
matching the request. Read specialist guides only when needed.

## 1. Give a command or render a book

Use the user's established profile and narrator. On the maintainer's Linux
GTX 1080 Ti machine the promoted profile is `audio-cpp` (Qwen3-TTS 1.7B Base
Q8_0 v2, Vulkan, American literary narrator, acoustic checks, synchronized
text and a 64 kbps M4B). Check `python3 environments.py --status` for
the current selection. Without a promotion the launcher uses Faster-Qwen.

```sh
./render_book.sh "book.epub"
./render_book.sh "book.epub" --inspect
./render_book.sh "book.epub" --chapter 3 --preview 150
./render_book.sh "book.epub" --preflight
./render_book.sh "book.epub" --cache-status
./render_book.sh --batch "Books" --preflight
```

Discover profiles with `./render_book.sh --list-profiles --json`. Use a
valid entry's `selector` as `--profile NAME`. Keep private names local.
On Windows use
`python audiobook.py --profile NAME "book.epub"`. Bare Python uses Kokoro
and flat output. Use `--help` for common flags and `--help-all` for all flags.

- For a command request, give the command. Start a long render only when
  requested. Use `--inspect` to check numbering and `--import-report` to
  review source exclusions.
- For [a folder of books](docs/USAGE.md#render-a-folder), omit `--preflight`
  to run sequentially. Preserve filenames for resume. Repeating the batch
  skips verified books. Use `--fail-fast` to stop on the first failed book.
- For voice cloning or excerpt selection, follow the [Qwen voice guide](docs/VOICE_CLONING.md).
  Compare natural sentence pacing across excerpts. Start with two short
  previews at 1.0× and leave the default narrator unchanged.
- Repeat the exact command to resume. Preserve source files, voices, model
  weights and `.cache/audio-star-renders/`. For unnamed
  older books use `--fast` for Faster-Qwen or `--no-fast` for standard Qwen. See [recovery](docs/USAGE.md#output-and-resume)
  for CPU cache migration, token restoration and cached exports.
- To replace a chapter, append `--regen-chapter N` to the original command.
  After listening approval, replace it with `--accept-chapter N`.
  See [chapter repair](docs/USAGE.md#replace-a-chapter).
- Profiles write to `out/library/Title/`, `out/previews/` and `out/reports/`.
  Use `--library-layout author` for `Author/[Series/]Title/`. The default
  also checks for existing author-organized exports before rendering.
  Keep synchronized JSON and VTT with the M4B. Reports can include book text.
  Use a separate `--out` for alternate editions.

## 2. Set up a new machine

```sh
python3 audiobook.py --doctor --json
python3 audiobook.py --profile NAME --doctor --json
python3 audiobook.py --profile NAME --validate --json
```

Use Python 3.11 or 3.12. On Windows use `python` or `py -3.12`.
Select a [profile](docs/HARDWARE.md) for the actual device and
[install its dependencies](docs/INSTALL.md) in an isolated environment.
For local changes copy a profile to `profiles/private/my-pc.toml` and use
`--profile my-pc`. Keep voice pairs in `voices/private/`. Never put private
settings in tracked templates or force-add ignored recordings or profiles.
Confirm large downloads before using `--no-offline`.

Validation uses a bundled sample. Report the resolved device, results,
limitations and listening path. Leave the user's books alone during tests.
Check [troubleshooting](docs/TROUBLESHOOTING.md) if setup fails.

## 3. Add a model or backend

Read [the adapter contract](docs/ADDING_A_MODEL.md). Review code before
execution. Keep device-specific changes in the profile or adapter. Reuse
the shared import, checkpoint, audit, export and synchronization pipeline.
Follow [validation](docs/VALIDATION.md) and [tuning](docs/OPTIMIZATION.md).
Mark unverified hardware experimental. Share sanitized reports only with permission.

Run `.venv/bin/python -m pytest -q` with `requirements-dev.txt` installed.
Keep fixtures and the bundled narrator in Git. Exclude generated books,
auditions, logs, private profiles and caches. See the [implementation plan](IMPLEMENTATION_PLAN.md)
for project history and planned work.
