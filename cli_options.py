"""Help and argument definitions. Keep this module standard-library only."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


def print_help(argv, *, launcher=False):
    """Handle help before resolving profiles, choosing an interpreter or loading TTS."""
    flags = argv[:argv.index("--")] if "--" in argv else argv
    if argv and not {"-h", "--help", "--help-all"}.intersection(flags):
        return False
    command = "./render_book.sh" if launcher else "python3 audiobook.py"
    if "--help-all" in flags:
        render_parser(command, launcher=launcher).print_help()
        if launcher:
            print(f"\nCheck an existing book offline with {command} --audit-book FILE.m4b [--chapter N]")
    elif tool := next((f for f in flags if f in ("--doctor", "--validate", "--list-profiles")), None):
        tool_parser(tool, command).print_help()
    else:
        example = command if launcher else command + " --profile kokoro-cpu"
        default = ("Uses the promoted profile, or Faster-Qwen if unset. Use --profile kokoro-cpu for CPU."
                   if launcher else "Direct Python uses Kokoro. Select a profile for library output.")
        managed = "  --job NAME           Save or resume an offline profile and command\n" if launcher else ""
        print(f"""Audio-Star | Turn an EPUB or TXT file into a local audiobook

Usage  {command} BOOK [options]
       {command} --batch DIRECTORY [options]
{default}

Common options
  --list-profiles      List built-in and private profiles (also --json)
  --profile NAME       Choose a rendering profile or TOML file
{managed}  --batch DIRECTORY    Render EPUB and TXT books one at a time
  --fail-fast          Stop a batch after the first failed book
  --doctor             Check hardware and installed packages
  --validate           Test a profile on the bundled sample
  --inspect            List chapters and word counts
  --preflight          Check the book and available resources
  --chapter N          Select a chapter by its number in --inspect
  --preview 150        Listen to about 150 words before rendering
  --audit              Add local Whisper transcription to audio checks
  --out DIRECTORY      Choose where to save the book
  --cache-status       Check progress without rendering
  --regen-chapter N    Audition a replacement chapter
  --accept-chapter N   Publish the replacement locally
  -h, --help           Show this quick guide
  --help-all           Show all options

  {example} "book.epub" --preview 150
  {example} "book.epub"

Repeat the same command to resume. See README.md for setup and downloads.""")
    return True


def tool_parser(tool, command="python3 audiobook.py"):
    validate = tool == "--validate"
    listing = tool == "--list-profiles"
    prefix = "" if listing else "--profile NAME " if validate else "[--profile NAME] "
    parser = argparse.ArgumentParser(
        prog=f"{command} {prefix}{tool}", allow_abbrev=False,
        description=("List built-in and private profiles without loading speech engines." if listing else
                     "Test interruption, resume and export with the bundled sample." if validate else
                     "Inspect this computer and the selected Python environment."))
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    if validate:
        parser.add_argument("--no-offline", action="store_true", help="allow initial model downloads")
        parser.add_argument("--no-audit", action="store_true", help="skip the profile's speech audit")
        parser.add_argument("--repeat", type=int, default=1, help="copies of the sample in one book (1–50)")
    return parser


def render_parser(command=None, *, launcher=False):
    defaults = ("The launcher uses the promoted profile or, if unset, Faster-Qwen on CUDA. Profiles default to offline 64 kbps M4B library output."
                if launcher else "Direct Python defaults to Kokoro, flat output and 96 kbps M4B.")
    ap = argparse.ArgumentParser(
        prog=command, usage="%(prog)s (BOOK | --batch DIRECTORY) [options]",
        description=f"Audio-Star | Full command reference\n{defaults}\n"
                    "Profiles set their own defaults. See docs/USAGE.md for examples.",
        formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--help-all", action="help", help="show the full command reference")
    # Profile dispatch happens before the render parser runs.
    if command:
        tools = ap.add_argument_group("Profiles and hardware")
        tools.add_argument("--list-profiles", action="store_true", help="list built-in and private profiles")
        tools.add_argument("--profile", metavar="NAME", help="use a named profile or a TOML file")
        tools.add_argument("--doctor", action="store_true", help="inspect the selected environment without a book")
        tools.add_argument("--validate", action="store_true", help="check a profile on the bundled book")
        tools.add_argument("--json", action="store_true", help="machine-readable --list-profiles, --doctor or --validate output")
        tools.add_argument("--repeat", metavar="N", help="repeat the validation sample 1–50 times")

    ap.add_argument("input", nargs="?", help=".txt or .epub file")

    group = ap.add_argument_group("Batch rendering")
    group.add_argument("--batch", type=Path, metavar="DIRECTORY",
                       help="render the folder's EPUB and TXT files sequentially, skipping verified books")
    policy = group.add_mutually_exclusive_group()
    policy.add_argument("--continue-on-error", action="store_true",
                        help="continue past individual book failures (batch default)")
    policy.add_argument("--fail-fast", action="store_true",
                        help="stop the queue on a failed book")
    group.add_argument("--cooldown", type=int, metavar="SECONDS",
                       help="wait this many seconds between batch renders")

    group = ap.add_argument_group("Engine and voice")
    group.add_argument("--engine", choices=["kokoro", "pocket", "qwen", "qwen-cpp", "vox", "fish", "adapter"],
                       default="kokoro", help="select a built-in engine or local adapter")
    group.add_argument("--adapter", type=Path, help="trusted Python file implementing create(config)")
    group.add_argument("--adapter-model", help="model identifier including weights and runtime revision")
    group.add_argument("--adapter-rate", type=int, help="adapter output sample rate in Hz")
    group.add_argument("--voice", help="Built-in voice (Kokoro supports blends). VoxCPM2/Fish use a reference audio file")
    group.add_argument("--lang", default=None,
                       help="Kokoro language code. Pocket and Qwen default to English")
    group.add_argument("--speed", type=float, default=1.0, help="narration speed multiplier (default 1)")
    group.add_argument("--device", default="auto", help="auto, cuda or cpu. Use vulkan for qwen-cpp. Local adapters may define additional devices")
    group.add_argument("--list-voices", action="store_true", help="show voices for this engine")
    group.add_argument("--style", help="narration direction for Qwen, Vox, Fish or an adapter")

    group = ap.add_argument_group("Library and output")
    group.add_argument("--out", default="out", help="output directory")
    group.add_argument("--library", action=argparse.BooleanOptionalAction, default=None,
                       help="organize finished books under OUT/library/Title")
    group.add_argument("--library-layout", choices=("title", "author"),
                       help="use Title folders (default for new books) or Author/[Series/]Title. Enables --library")
    group.add_argument("--series", help="override the EPUB series name")
    group.add_argument("--series-number", help="series position, e.g. 2 or 2.5")
    group.add_argument("--cache-dir", type=Path, help="separate working cache directory (defaults to output directory)")
    group.add_argument("--format", default="m4b", choices=["m4b", "mp3", "wav"], help="audio file format")
    group.add_argument("--split", action="store_true", help="produce per-chapter files")
    group.add_argument("--bitrate", type=int, default=96, metavar="KBPS", help="target bitrate for compressed audio")
    group.add_argument("--title", help="book title for audio metadata (defaults to input filename or EPUB title)")
    group.add_argument("--author", help="book author for audio metadata (defaults to EPUB author, if available)")
    cover_group = group.add_mutually_exclusive_group()
    cover_group.add_argument("--cover", type=Path, help="override with a local cover image")
    cover_group.add_argument("--no-cover", action="store_true", help="do not embed the source EPUB cover")

    group = ap.add_argument_group("Checkpoints")
    group.add_argument("--compact-cache", action="store_true",
                       help="compact new staged Qwen caches after verification, keeping recoverable tokens")
    group.add_argument("--keep-cache", action=argparse.BooleanOptionalAction, default=None,
                       help="retain completed audio for future exports without resynthesis")
    group.add_argument("--cached-only", action="store_true", help="export existing complete cache only. Never load a TTS model")
    group.add_argument("--cache-status", action="store_true", help="show reusable audio/token checkpoints without rendering")

    group = ap.add_argument_group("Qwen")
    group.add_argument("--qwen-dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto",
                       help="inference precision for Qwen")
    group.add_argument("--qwen-decoder", choices=["auto", "cpu", "cuda", "staged"], default="auto",
                       help="use staged CUDA to generate speech tokens and decode them in separate passes")
    group.add_argument("--fast", action=argparse.BooleanOptionalAction, default=False,
                       help="use staged FP32 Faster-Qwen. Use --no-fast for standard Qwen")
    group.add_argument("--qwen-size", choices=["1.7b", "0.6b"], default="1.7b", help="staged Qwen Base model size")
    group.add_argument("--reuse-cpu-cache", action="store_true",
                       help="explicitly reuse otherwise identical cached CPU-decoded WAVs in staged Qwen renders")
    group.add_argument("--qwen-reference", type=Path, help="use a synthetic/consented narrator reference WAV (Qwen Base)")
    group.add_argument("--qwen-reference-text", type=Path, help="exact reference transcript. Defaults to reference WAV's .txt sibling")
    group.add_argument("--qwen-base-text-mode", choices=["full", "streaming"], default=None,
                       help="Qwen Base text conditioning mode")

    group = ap.add_argument_group("Qwen Base via audio.cpp")
    group.add_argument("--audiocpp-server", type=Path, help="local audio.cpp 0.9.8 Vulkan server executable")
    group.add_argument("--qwen-gguf", type=Path, help="local 1.7B Base Q8_0 v2 GGUF")

    group = ap.add_argument_group("VoxCPM2")
    group.add_argument("--vox-dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto", help="VoxCPM2 precision")
    group.add_argument("--vox-reference-text", type=Path,
                       help="exact reference transcript, enables continuation cloning")

    group = ap.add_argument_group("Fish Audio")
    group.add_argument("--audiocpp", type=Path, help="audio.cpp CLI path (auto-detects a local portable install)")
    group.add_argument("--fish-model", type=Path, help="local S2 Pro GGUF (auto-detects previously cached Q8 model)")
    group.add_argument("--fish-backend", choices=["vulkan", "cpu", "cuda"], default=None, help="audio.cpp backend")
    group.add_argument("--fish-reference-text", type=Path, help="reference transcript. Defaults to reference WAV's .txt sibling")
    group.add_argument("--fish-seed", type=int, default=None, help="Fish sampling seed (default 342)")

    group = ap.add_argument_group("Downloads and previews")
    group.add_argument("--offline", action=argparse.BooleanOptionalAction, default=False,
                       help="use cached files only. Use --no-offline to allow first downloads")
    group.add_argument("--preview", nargs="?", const=120, type=int, metavar="WORDS",
                       help="render approximately N words, ending at a sentence boundary when possible (default 120)")
    group.add_argument("--chapter", type=int, help="select a 1-based chapter, useful with --preview")

    group = ap.add_argument_group("Chapter replacement")
    retake = group.add_mutually_exclusive_group()
    retake.add_argument("--regen-chapter", "--regenerate-chapter", type=int, metavar="N",
                           help="audition a fresh take of chapter N without replacing the existing book")
    retake.add_argument("--accept-chapter", type=int, metavar="N",
                           help="rebuild the book with the latest completed preview of chapter N")
    group.add_argument("--chapter-pronunciations", type=Path, metavar="JSON",
                       help="additional pronunciation rules for --regen-chapter only")

    group = ap.add_argument_group("Source text and pacing")
    group.add_argument("--no-unwrap", action="store_true", help="preserve TXT line breaks")
    group.add_argument("--import-report", action="store_true",
                       help="print JSON with excluded source text and exit before synthesis")
    group.add_argument("--preflight", action="store_true", help="estimate resources and check input without rendering")
    group.add_argument("--inspect", action="store_true", help="list chapters without loading a model")
    group.add_argument("--paragraph-pause", type=float, default=.45, metavar="SECONDS", help="pause after a paragraph")
    group.add_argument("--sentence-pause", type=float, default=.15, metavar="SECONDS", help="pause between sentences")
    group.add_argument("--chunk-chars", type=int, help="maximum characters per narration segment")
    group.add_argument("--continuous-context", action=argparse.BooleanOptionalAction, default=False,
                       help="combine adjacent short paragraphs within the segment limit for context-driven prosody")
    group.add_argument("--pronunciations", type=Path, help="JSON object of word/phrase replacements")

    group = ap.add_argument_group("Speech audit")
    group.add_argument("--audio-checks", action=argparse.BooleanOptionalAction, default=False,
                       help="check for replay, long pauses and volume outliers without Whisper")
    group.add_argument("--audit", action=argparse.BooleanOptionalAction, default=False,
                       help="after synthesis, verify spoken words with local Whisper")
    group.add_argument("--audit-python", help="Python interpreter with faster-whisper installed (auto-detects .venv-audit or .venv)")
    group.add_argument("--audit-model", default=None, help="Whisper checkpoint for the audit (default large-v3)")
    group.add_argument("--audit-language", choices=["en"], help="assume English during audit (default detects language)")
    group.add_argument("--audit-device", choices=("auto", "cuda", "cpu"),
                       help="Whisper device, independent of synthesis (default auto, CUDA then CPU)")

    group = ap.add_argument_group("Synchronized text")
    group.add_argument("--sync-text", action=argparse.BooleanOptionalAction, default=None,
                       help="export original text with chapter and segment timestamps (JSON + WebVTT)")
    group.add_argument("--readalong-epub", action="store_true",
                       help="also export a synchronized EPUB 3 with embedded audio (combined M4B only)")
    group.add_argument("--readalong-language", default=None, help="BCP 47 language tag for the read-along EPUB (defaults to EPUB metadata or en)")
    return ap


if __name__ == "__main__":
    print_help(sys.argv[1:], launcher=True)
