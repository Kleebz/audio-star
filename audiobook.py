"""Generate audiobooks from .txt or .epub using local TTS.

Usage:
  python audiobook.py book.txt                       # single book.m4b (default)
  python audiobook.py book.txt --format mp3          # single book.mp3
  python audiobook.py book.txt --format mp3 --split  # per-chapter MP3s
  python audiobook.py book.txt --format wav --split  # per-chapter WAVs (no ffmpeg needed)

List voices:
  python audiobook.py --list-voices
"""
from __future__ import annotations

from contextlib import ExitStack
import gc
import hashlib
import json
import math
import os
import posixpath
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import re
import shlex
import shutil
import subprocess
import sys
import time
import tempfile
import warnings
from urllib.parse import unquote, urlsplit

from cli_options import print_help, render_parser

# Bootstrap before importing numpy, ebooklib or a speech backend. This also
# makes the doctor usable on a fresh checkout and supports non-Bash hosts.
if __name__ == "__main__":
    if print_help(sys.argv[1:]):
        raise SystemExit(0)
    options = sys.argv[1:sys.argv.index("--")] if "--" in sys.argv else sys.argv[1:]
    if any(arg.split("=")[0] in ("--profile", "--list-profiles", "--doctor", "--validate") for arg in options):
        from profile_cli import dispatch
        raise SystemExit(dispatch(sys.argv[1:]))

import environments
from engines import (DEFAULT_VOICES, KOKORO_VOICES, POCKET_VOICES, QWEN_SMALL_MODEL,
                     QWEN_VOICES, QWEN_STYLE, QWEN_MODEL, QWEN_BASE_MODEL, VOX_MODEL, engine_version, load_engine, engine_sample_rate,
                     resolve_device, qwen_precision, qwen_decoder_device, vox_precision, tempo_filter,
                     FishEngine, find_fish_runtime, audio_cpp_version)
from narration import load_pronunciations, cache_key, narration_chunks, preview_excerpt, render_chapter, valid_wav, chapter_audit_entries
from library_output import check_destination, read_metadata
from preflight import lock_paths, preflight
from import_check import ImportReport, clean_markup, compact, heading_title, space_headings
from chapter_titles import display_title, section_heading
from chapter_regen import ChapterRetake, active_jobs
from render_output import staged_exports, validate_audio, validate_companions
from qwen_staged import compact_cache, ChapterJob, QwenGpuDecoder, cache_status, legacy_cpu_cache, prepare_audio, reuse_cpu_audio
from sync_text import export_sync
from book_metadata import epub_cover, prepare_cover
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

VOICES = KOKORO_VOICES


def list_voices(engine: str = "kokoro") -> None:
    if engine == "qwen-cpp":
        print("Qwen Base via audio.cpp uses --qwen-reference WAV and its matching transcript.")
        return
    if engine == "fish":
        print("Fish Audio S2 Pro uses a synthetic/consented reference WAV and its transcript, not fixed presets.")
        return
    if engine == "vox":
        print("VoxCPM2/Fish use a reference audio file instead of fixed presets. Create a synthetic narrator with design_voice.py --engine vox.")
        return
    if engine == "qwen":
        print("Qwen3-TTS 1.7B CustomVoice (Ryan and Aiden are native English speakers):")
        for voice in QWEN_VOICES:
            print(f"  {voice}")
        return
    if engine == "pocket":
        print("Pocket TTS (English presets):")
        for voice in POCKET_VOICES:
            print(f"  {voice}")
        return
    for lang, description in (("a", "American English"), ("b", "British English")):
        print(f"{description} (lang_code='{lang}'):")
        for voice in VOICES[lang]:
            print(f"  {voice}")
    print("More voices: https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md")


CHAPTER_RE = re.compile(r"^[ \t]*(chapter|part|book|letter)[ \t]+[\dIVXLCM]+\b[^\n]*$", re.IGNORECASE | re.MULTILINE)


def unwrap_hard_wraps(text: str) -> str:
    """Collapse single newlines inside paragraphs to spaces; preserve blank-line breaks.

    Hard-wrapped .txt (Project Gutenberg, OCR dumps) breaks lines at ~70 chars regardless
    of sentence structure, causing Kokoro to insert a pause at every line end.
    """
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r" +", " ", text)
    return text


def strip_gutenberg_boilerplate(text: str, report: ImportReport, document: str) -> str:
    markers = list(re.finditer(r"(?im)^\*{3}[ \t]*(START|END) OF (?:THE|THIS) PROJECT GUTENBERG.*$", text))
    if not markers:
        return text
    if [m[1].upper() for m in markers] != ["START", "END"] or not all(
            m[0].rstrip().endswith("***") for m in markers):
        report.warnings.append(f"Ambiguous Gutenberg markers in {document}. Kept the text.")
        report.changed = True
        return text
    report.exclude(document, "Gutenberg header", text[:markers[0].end()])
    report.exclude(document, "Gutenberg footer", text[markers[1].start():])
    return text[markers[0].end():markers[1].start()]


def read_txt(path: Path, unwrap: bool = True, *, report=None) -> list[tuple[str, str]]:
    report = report or ImportReport()
    text = path.read_text(encoding="utf-8-sig")
    text = space_headings(strip_gutenberg_boilerplate(text, report, path.name), report)
    # Allow the narrator's sentence stop after headings, but no edits to prose.
    report.expected.append(CHAPTER_RE.sub(
        lambda m: m[0] if m[0].rstrip().endswith((".", "!", "?")) else m[0] + ".", text))

    def body_text(body):
        return (unwrap_hard_wraps(body) if unwrap else body).strip()

    # Find headings BEFORE unwrapping or single-newline headings disappear.
    matches = list(CHAPTER_RE.finditer(text))
    if not matches:
        body = body_text(text)
        report.titles[path.stem] = section_heading(text) or path.stem.replace("_", " ")
        return [(path.stem, body)] if body else []
    chapters = []
    intro = body_text(text[:matches[0].start()])
    if intro:
        if len(intro) <= 50:
            report.changed = True
        chapters.append(("00_intro", intro))
        report.titles["00_intro"] = section_heading(text) or "Introduction"
    for i, m in enumerate(matches):
        title = m.group(0).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = body_text(text[m.end():end])
        if not body:
            report.changed = True
        spoken_title = title if title.endswith((".", "!", "?")) else title + "."
        name = safe_name(f"{i+1:02d}_{title}")
        report.titles[name] = display_title(title)
        chapters.append((name, f"{spoken_title}\n\n{body}".strip()))
    return chapters


def read_epub(path: Path, book=None) -> list[tuple[str, str]]:
    from ebooklib import epub

    chapters, _ = extract_epub(book if book is not None else epub.read_epub(str(path)))
    return chapters


def extract_epub(book, *, report=None):
    """Return narration text and the matching checkpoint extraction version."""
    from ebooklib import epub, ITEM_DOCUMENT
    from bs4 import BeautifulSoup, NavigableString

    report = report or ImportReport()
    version = "gutenberg-clean-html-v3"
    illustrated = "illustrated-epub-v4"
    chapters = []
    def is_text_document(item):
        # Some EPUB generators incorrectly declare HTML spine resources as
        # text/html rather than application/xhtml+xml. Ebooklib then exposes
        # them as generic EpubItem objects, but they still contain readable
        # local book text and belong to the publisher's spine.
        return item is not None and (
            item.get_type() == ITEM_DOCUMENT or item.media_type == "text/html"
        )
    def normalize_href(href):
        return posixpath.normpath(unquote(href))

    def toc_links(entries):
        for entry in entries:
            if isinstance(entry, (tuple, list)):
                if entry:
                    yield entry[0]
                if len(entry) > 1:
                    yield from toc_links(entry[1])
            else:
                yield entry

    # EPUBs sometimes put several chapters in one spine document and point
    # their publisher-supplied TOC at in-document IDs. Preserve those chapters
    # instead of treating the entire document as one enormous track.
    toc_anchors = {}
    document_titles = {}
    for entry in toc_links(book.toc):
        href = urlsplit(getattr(entry, "href", "") or "")
        if not href.path or href.scheme or href.netloc:
            continue
        document = normalize_href(href.path)
        label = getattr(entry, "title", "")
        if href.fragment:
            toc_anchors.setdefault(document, {})[unquote(href.fragment)] = label
        elif label:
            document_titles.setdefault(document, label)
    guide_types = {}
    for reference in book.guide:
        href = urlsplit(reference.get("href", "") or "")
        if reference.get("type") in ("cover", "toc") and href.path and not href.fragment and not href.scheme and not href.netloc:
            guide_types[normalize_href(href.path)] = reference["type"]
    # Spine is the publisher's reading order; manifest order is not.
    items = []
    seen = set()
    for entry in book.spine:
        item_id, linear = entry if isinstance(entry, tuple) else (entry, "yes")
        item = book.get_item_with_id(item_id)
        if item is None:
            raise ValueError(f"Missing EPUB reading-order document: {item_id}")
        if is_text_document(item) and item_id not in seen:
            if linear == "no" and not isinstance(item, epub.EpubNav):
                report.warnings.append(f"Included supplementary document {item.get_name()}.")
                report.changed = True
            items.append(item)
            seen.add(item_id)
    if not book.spine:
        items = [item for item in book.get_items() if is_text_document(item)]
    # Navigation files outside the spine contain no reading-order chapters.
    # Report other detached text resources for review instead of guessing order.
    if book.spine:
        for item in book.get_items():
            if (is_text_document(item) and item.id not in seen and not isinstance(item, epub.EpubNav)):
                page = BeautifulSoup(item.get_content(), "html.parser")
                extra = (page.body or page).get_text(" ", strip=True)
                if extra:
                    report.exclude(item.get_name(), "outside EPUB reading order", extra)
                    report.warnings.append(f"Text outside the reading order in {item.get_name()}. See --import-report.")
    def append_chapter(key_title, text, heading, toc):
        # Keep the previous filename for resumable jobs, including old "Section N" keys.
        number = len(chapters) + 1
        name = safe_name(f"{number:02d}_{key_title}")
        report.titles[name] = display_title(heading, toc, body=text, fallback=f"Chapter {number}")
        chapters.append((name, text))

    previous_part = None
    idx = 0
    for item in items:
        item_name = normalize_href(item.get_name())
        # Ebookmaker splits large files between paragraphs even if the
        # chapter continues. Require consecutive parts and real TOC anchors.
        part = re.fullmatch(r"(.+)-(\d+)\.htm\.xhtml", item_name)
        continuation = part and previous_part == (part[1], int(part[2]) - 1)
        previous_part = None
        soup = BeautifulSoup(item.get_content(), "html.parser")
        body = soup.body or soup
        guide_type = guide_types.get(item_name)
        if isinstance(item, epub.EpubCoverHtml):
            guide_type = "cover"
        if clean_markup(body, item_name, report, guide_type=guide_type):
            version = illustrated
        if isinstance(item, epub.EpubNav):
            if not body.get_text(strip=True):
                continue
            report.changed = True
        idx += 1
        for heading in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            for node in list(heading.strings):
                if not node.find_parent(class_="caption") and not node.find_parent("figcaption"):
                    spaced = space_headings(str(node), report)
                    if spaced != node:
                        node.replace_with(NavigableString(spaced))
        title_tag = body.find(["h1", "h2", "h3"])
        page_number = re.fullmatch(r"page[_-]?(\d+)", Path(item.get_name()).stem, re.I)
        title = (title_tag.get_text(" ", strip=True) if title_tag else
                 f"Page {page_number.group(1)}" if page_number else f"Section {idx}")
        if title_tag:
            title = heading_title(title_tag, title, report)
        display_heading = title if title_tag else ""
        if not display_heading:
            secondary = body.find(["h4", "h5", "h6"])
            if secondary:
                display_heading = secondary.get_text(" ", strip=True)
        anchors = toc_anchors.get(item_name, {})
        toc_title = document_titles.get(item_name, "")
        if len(anchors) == 1:
            anchor, label = next(iter(anchors.items()))
            if body.find(id=anchor) or body.find(attrs={"name": anchor}):
                toc_title = label or toc_title
        markers = []
        if len(anchors) > 1:
            for tag in body.find_all(lambda element: element.get("id") in anchors or element.get("name") in anchors):
                anchor = tag.get("id") if tag.get("id") in anchors else tag.get("name")
                if anchor is None or any(previous[0] == anchor for previous in markers):
                    continue
                marker = f"\ue000AUDIOSTAR_TOC_{len(markers)}\ue001"
                tag.insert_before(NavigableString(f"\n\n{marker}\n\n"))
                key_title = heading_title(tag, anchors[anchor] or title, report)
                heading = ""
                if tag.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                    heading = key_title if tag.select_one(".caption, figcaption") else tag.get_text(" ", strip=True)
                markers.append((anchor, marker, key_title, heading))
        # Inline elements (italics, links, emphasis) stay in their sentences.
        for tag in body.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li",
                                 "blockquote", "div", "section", "br", "hr"]):
            tag.insert_before(NavigableString("\n\n"))
            tag.insert_after(NavigableString("\n\n"))
        # Adjacent table cells may have no whitespace or block delimiters.
        for cell in body.select("td, th"):
            sibling = cell.next_sibling
            if (getattr(sibling, "name", None) in ("td", "th")
                    and cell.get_text()[-1:].strip() and sibling.get_text()[:1].strip()):
                cell.insert_after(NavigableString(" "))
                report.changed = True
        text = "\n\n".join(re.sub(r"\s+", " ", block).strip()
                           for block in re.split(r"\n\s*\n", body.get_text()) if block.strip()).strip()
        if "***" in text:
            before = len(report.exclusions)
            text = strip_gutenberg_boilerplate(text, report, item_name).strip()
            if len(report.exclusions) != before:
                header, footer = report.exclusions[before:]
                report.expected[-1] = compact(report.expected[-1]).removeprefix(
                    compact(header["text"])).removesuffix(compact(footer["text"]))
        # Earlier versions dropped short sections on a title or filename match.
        # Retaining them changes chapter numbers, so isolate only affected caches.
        if text and len(text) < 200 and (re.search(r"\b(cover|contents|copyright)\b", title, re.I) or
                re.fullmatch(r"(?:cover|coverpage|toc|contents|copyright)(?:[_-].*)?", Path(item_name).stem, re.I)):
            report.changed = True
        if markers:
            # The markers have been inserted in document order. Keep any
            # unanchored introduction and never discard source text.
            parts = re.split("|".join(re.escape(marker) for _, marker, _, _ in markers), text)
            intro_heading = display_heading if display_heading and parts[0].strip().startswith(display_heading) else ""
            section_titles = [(title, intro_heading, toc_title)] + [
                (key, heading, anchors[anchor]) for anchor, _, key, heading in markers]
            if part and markers[-1][0].startswith("pgepubid"):
                previous_part = part[1], int(part[2])
            if continuation and previous_part and chapters and parts[0].strip():
                name, prior = chapters[-1]
                chapters[-1] = name, prior + "\n\n" + parts[0].strip()
                parts[0] = ""
                version = illustrated
            for (key, heading, label), section_text in zip(section_titles, parts):
                section_text = section_text.strip()
                if section_text:
                    append_chapter(key, section_text, heading, label)
            continue
        if text:
            append_chapter(title, text, display_heading or (title if page_number else ""), toc_title)
    return chapters, "source-preserving-v5" if report.changed else version


def safe_name(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[^\w\s-]", "", s).strip().replace(" ", "_")
    return s[:80] or "chapter"


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def run_ffmpeg_with_progress(args: list[str], total_seconds: float) -> None:
    """Run ffmpeg and stream progress, without risking a stderr pipe deadlock."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-progress", "pipe:1", "-nostats", *args]
    with tempfile.TemporaryFile(mode="w+t") as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                if not line.startswith("out_time_ms="):
                    continue
                try:
                    secs = int(line.split("=", 1)[1]) / 1_000_000
                except ValueError:
                    continue
                pct = min(100.0, max(0.0, 100.0 * secs / total_seconds)) if total_seconds else 0.0
                print(f"\r    {pct:5.1f}%  ({secs/60:.1f} / {total_seconds/60:.1f} min)",
                      end="", flush=True)
            rc = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
        if rc:
            errors.seek(0)
            raise RuntimeError(f"ffmpeg encoding failed: {errors.read().strip()}")
        print(f"\r    100.0%  ({total_seconds/60:.1f} / {total_seconds/60:.1f} min)")


def metadata_escape(value: str) -> str:
    return (value.replace("\\", "\\\\").replace("=", "\\=")
            .replace(";", "\\;").replace("#", "\\#").replace("\n", " ").replace("\r", " "))


def build_chapter_metadata(titles: list[str], durations: list[float],
                           title: str | None = None, author: str | None = None) -> str:
    """Build an ffmpeg FFMETADATA1 file with chapter markers in ms."""
    lines = [";FFMETADATA1"]
    if title:
        lines.extend([f"title={metadata_escape(title)}", f"album={metadata_escape(title)}"])
    if author:
        lines.extend([f"artist={metadata_escape(author)}", f"album_artist={metadata_escape(author)}"])
    if title or author:
        lines.append("genre=Audiobook")
    lines.append("media_type=2")
    start_ms = 0
    total = 0.0
    for title, dur in zip(titles, durations):
        total += dur
        end_ms = round(total * 1000)
        safe_title = metadata_escape(title)
        lines.extend(["", "[CHAPTER]", "TIMEBASE=1/1000",
                      f"START={start_ms}", f"END={end_ms}", f"title={safe_title}"])
        start_ms = end_ms
    return "\n".join(lines) + "\n"


def cover_attachment(index: int) -> list[str]:
    return ["-map", f"{index}:v:0", "-c:v", "copy", "-disposition:v:0", "attached_pic",
            "-metadata:s:v:0", "title=Cover", "-metadata:s:v:0", "comment=Cover (front)"]


def concat_chapters(wav_paths: list[Path], titles: list[str], durations: list[float],
                    fmt: str, out_path: Path, tmp_dir: Path, bitrate: int = 96,
                    title: str | None = None, author: str | None = None,
                    cover: Path | None = None) -> None:
    """Concatenate chapter WAVs into a single output file (with chapter markers for m4b)."""
    concat_file = tmp_dir / "concat.txt"
    with open(concat_file, "w", encoding="utf-8") as f:
        for p in wav_paths:
            abs_path = p.resolve().as_posix().replace("'", r"'\''")
            f.write(f"file '{abs_path}'\n")

    total_seconds = sum(durations)
    base_args = ["-f", "concat", "-safe", "0", "-i", str(concat_file)]
    if fmt == "m4b":
        meta_file = tmp_dir / "chapters.txt"
        meta_file.write_text(build_chapter_metadata(titles, durations, title, author), encoding="utf-8")
        run_ffmpeg_with_progress(
            base_args + ["-i", str(meta_file), *(["-i", str(cover)] if cover else []),
                         "-map", "0:a:0", *(cover_attachment(2) if cover else []), "-map_metadata", "1", "-map_chapters", "1",
                         "-codec:a", "aac", "-b:a", f"{bitrate}k", "-movflags", "+faststart", str(out_path)],
            total_seconds,
        )
    elif fmt == "mp3":
        run_ffmpeg_with_progress(
            base_args + [*(["-i", str(cover), "-map", "0:a:0", *cover_attachment(1)] if cover else []),
                         "-codec:a", "libmp3lame", "-b:a", f"{bitrate}k", "-id3v2_version", "3",
                         *(["-metadata", f"title={title}", "-metadata", f"album={title}"] if title else []),
                         *(["-metadata", f"artist={author}"] if author else []), str(out_path)],
            total_seconds,
        )
    elif fmt == "wav":
        run_ffmpeg_with_progress(
            base_args + ["-codec:a", "pcm_s16le", str(out_path)],
            total_seconds,
        )


def main() -> int:
    with ExitStack() as stack:
        return run(stack)


def run(stack, *, after_chapter=None, batch_job=None) -> int:
    ap = render_parser()
    args = ap.parse_args()
    if args.library_layout:
        if args.library is False:
            ap.error("--library-layout cannot be combined with --no-library")
        args.library = True
    if batch_job is not None:
        args.input = batch_job.source
        args.sync_text = True
    elif args.batch is not None:
        from batch_render import run_batch
        return run_batch(args, ap)
    elif args.continue_on_error or args.fail_fast or args.cooldown is not None:
        ap.error("--continue-on-error, --fail-fast and --cooldown require --batch DIRECTORY")

    if args.engine == "adapter":
        if not args.adapter or not args.adapter.is_file() or not args.adapter_model:
            ap.error("--engine adapter requires --adapter FILE and --adapter-model ID")
        if not args.adapter_rate or not 8000 <= args.adapter_rate <= 192000:
            ap.error("--adapter-rate must be between 8000 and 192000 Hz")
        if not re.fullmatch(r"[A-Za-z0-9:_-]+", args.device):
            ap.error("invalid adapter device")
        if args.list_voices:
            print("The selected adapter defines --voice. See its documentation.")
            return 0
    elif any(v is not None for v in (args.adapter, args.adapter_rate, args.adapter_model)):
        ap.error("adapter options require --engine adapter")
    elif args.engine == "qwen-cpp":
        if args.device not in ("auto", "vulkan"):
            ap.error("qwen-cpp requires --device vulkan")
        if args.speed != 1 or (args.lang or "en").lower() not in ("en", "english"):
            ap.error("qwen-cpp supports English at natural speed only")
        if not args.qwen_reference and not args.list_voices:
            ap.error("qwen-cpp requires --qwen-reference WAV and a matching transcript")
    elif args.device not in ("auto", "cuda", "cpu"):
        ap.error("built-in engines require --device auto, cuda or cpu")
    if args.engine != "qwen-cpp" and (args.audiocpp_server or args.qwen_gguf):
        ap.error("--audiocpp-server and --qwen-gguf require --engine qwen-cpp")

    chapter_number = args.regen_chapter if args.regen_chapter is not None else args.accept_chapter
    if args.chapter_pronunciations and args.regen_chapter is None:
        ap.error("--chapter-pronunciations requires --regen-chapter")
    if chapter_number is not None:
        if (args.chapter is not None or args.preview is not None or args.inspect or args.cache_status
                or args.cached_only or args.keep_cache is False):
            ap.error("use chapter regeneration separately from --chapter, --preview, --inspect, "
                     "--cache-status, --cached-only and --no-keep-cache")
        if not args.sync_text and not args.readalong_epub:
            ap.error("chapter regeneration requires a synchronized book and --sync-text")
    if args.preflight and (args.inspect or args.cache_status):
        ap.error("use --preflight separately from --inspect and --cache-status")
    if args.series_number and not re.fullmatch(r"\d+(?:\.\d+)?", args.series_number):
        ap.error("--series-number requires a numeric position")
    if args.readalong_epub:
        if args.format != "m4b" or args.split:
            ap.error("--readalong-epub requires a combined M4B output")
        args.sync_text = True

    if args.list_voices:
        list_voices(args.engine)
        return 0
    if args.engine not in ("qwen", "qwen-cpp") and (args.qwen_reference or args.qwen_reference_text):
        ap.error("Qwen reference options require --engine qwen or qwen-cpp")
    if args.engine != "qwen" and (args.qwen_dtype != "auto" or args.qwen_decoder != "auto" or args.qwen_base_text_mode):
        ap.error("Qwen precision, decoder and text mode options require --engine qwen")
    if args.fast or args.qwen_size == "0.6b":
        if args.engine != "qwen" or args.qwen_decoder != "staged" or not args.qwen_reference:
            ap.error("--fast and --qwen-size 0.6b require staged Qwen with a reference voice")
        if args.reuse_cpu_cache:
            ap.error("Original CPU checkpoints require standard Qwen 1.7B")
    if args.fast and args.qwen_dtype != "float32":
        ap.error("--fast requires --qwen-dtype float32")
    if args.reuse_cpu_cache and (args.engine != "qwen" or args.qwen_decoder != "staged"):
        ap.error("--reuse-cpu-cache requires --engine qwen --qwen-decoder staged")
    if args.engine != "fish" and any(value is not None for value in
                (args.audiocpp, args.fish_model, args.fish_backend, args.fish_reference_text, args.fish_seed)):
        ap.error("Fish options require --engine fish")
    if args.fish_seed is not None and args.fish_seed < 0:
        ap.error("--fish-seed must be nonnegative")
    if args.style is not None and args.engine not in ("qwen", "vox", "fish", "adapter"):
        ap.error("--style requires --engine qwen, vox, fish or adapter")
    if (args.vox_dtype != "auto" or args.vox_reference_text) and args.engine != "vox":
        ap.error("Vox precision and transcript options require --engine vox")
    if args.vox_reference_text and args.style is not None:
        ap.error("Vox continuation mode uses the reference delivery; omit --style")
    if args.qwen_base_text_mode and not args.qwen_reference:
        ap.error("--qwen-base-text-mode requires --qwen-reference")
    if args.qwen_reference_text and not args.qwen_reference:
        ap.error("--qwen-reference-text requires --qwen-reference")
    if args.qwen_reference and (args.voice or args.style is not None):
        ap.error("Qwen Base reference mode uses its reference voice/style; omit --voice and --style")
    if not args.input:
        ap.error("input file required (or pass --list-voices)")
    if not .5 <= args.speed <= 2:
        ap.error("--speed must be between 0.5 and 2")
    if not 32 <= args.bitrate <= 320:
        ap.error("--bitrate must be between 32 and 320 kbps")
    if args.cover and args.format == "wav":
        ap.error("cover art is supported for M4B and MP3, not WAV")
    for pause in (args.paragraph_pause, args.sentence_pause):
        if not math.isfinite(pause) or not 0 <= pause <= 5:
            ap.error("pauses must be between 0 and 5 seconds")
    max_chars = 800 if args.engine in ("qwen", "vox", "fish") else 400
    if args.engine == "qwen-cpp":
        max_chars = 450
    if args.chunk_chars is not None and not 32 <= args.chunk_chars <= max_chars:
        ap.error(f"--chunk-chars must be between 32 and {max_chars}")
    if args.preview is not None and args.preview <= 0:
        ap.error("--preview must be a positive word count")
    if (args.audit_python or args.audit_model or args.audit_device or args.audit_language) and not args.audit:
        ap.error("--audit-python, --audit-model, --audit-language and --audit-device require --audit")

    path = Path(args.input)
    if not path.is_file():
        ap.error(f"file not found: {path}")
    if path.suffix.lower() not in (".txt", ".epub"):
        ap.error("supported file types: .txt and .epub")
    epub_book = None
    source_report = ImportReport()
    try:
        if path.suffix.lower() == ".epub":
            from ebooklib import epub
            epub_book = epub.read_epub(str(path))
            chapters, extraction = extract_epub(epub_book, report=source_report)
        else:
            chapters = read_txt(path, unwrap=not args.no_unwrap, report=source_report)
        import_data = source_report.as_dict(path, chapters)
    except (ValueError, OSError) as exc:
        ap.error(f"Cannot import {path.name}: {exc}")
    if args.import_report:
        print(json.dumps(import_data, ensure_ascii=False, indent=2))
        return 0
    if not args.cache_status:
        source_report.describe(import_data)
    if not chapters:
        ap.error("no chapters found")
    if chapter_number is not None and not 1 <= chapter_number <= len(chapters):
        ap.error(f"chapter number must be between 1 and {len(chapters)}")
    if args.inspect:
        for i, (name, body) in enumerate(chapters, 1):
            print(f"{i:3}. {source_report.titles[name]} ({len(body.split()):,} words)")
        return 0
    book_title = args.title or path.stem.replace("_", " ")
    book_author = args.author
    if epub_book is not None:
        epub_titles = epub_book.get_metadata("DC", "title")
        epub_authors = epub_book.get_metadata("DC", "creator")
        if not args.title and epub_titles:
            book_title = epub_titles[0][0] or book_title
        if not args.author and epub_authors:
            book_author = ", ".join(item[0] for item in epub_authors if item[0]) or None
        if args.readalong_epub and args.readalong_language is None:
            epub_language = epub_book.get_metadata("DC", "language")
            if epub_language and epub_language[0][0]:
                args.readalong_language = epub_language[0][0]
    metadata = read_metadata(epub_book, book_title, book_author, args.series, args.series_number)
    if (args.series or args.series_number) and not args.library:
        ap.error("series metadata requires --library")
    if args.series_number and not metadata.series:
        ap.error("--series-number requires --series or an EPUB series")
    if args.readalong_language is None:
        args.readalong_language = "en"
    if args.engine in ("vox", "fish") and not (args.voice and Path(args.voice).is_file()):
        ap.error(f"{args.engine} needs --voice with a local synthetic/consented reference WAV")
    if args.chapter is not None:
        if not 1 <= args.chapter <= len(chapters):
            ap.error(f"--chapter must be between 1 and {len(chapters)}")
        chapters = [chapters[args.chapter - 1]]
    if args.preview is not None:
        name, body = chapters[0]
        chapters = [(name, preview_excerpt(body, args.preview))]

    replacements = {}
    if args.pronunciations:
        try:
            replacements = load_pronunciations(args.pronunciations)
        except (OSError, ValueError) as exc:
            ap.error(f"invalid pronunciations file: {exc}")

    needs_ffmpeg = args.format != "wav" or not args.split or (args.engine in ("pocket", "qwen", "vox", "fish") and args.speed != 1)
    if needs_ffmpeg and shutil.which("ffmpeg") is None:
        ap.error("ffmpeg is required for encoding or Pocket/Qwen/Vox/Fish speed changes; install it or use --format wav --split at speed 1")

    if args.format != "wav" and shutil.which("ffprobe") is None:
        ap.error("ffprobe is required for export verification. Install FFmpeg with ffprobe.")
    cover_data = None
    if args.format != "wav" and not args.no_cover:
        try:
            image = (args.cover.read_bytes(), args.cover.name) if args.cover else (epub_cover(epub_book) if epub_book is not None else None)
            if image:
                with tempfile.TemporaryDirectory() as temporary:
                    source_image = Path(temporary) / ("cover-input" + Path(image[1]).suffix)
                    source_image.write_bytes(image[0])
                    normalized = prepare_cover(source_image, Path(temporary) / "cover.jpg")
                    cover_data = normalized.read_bytes()
                print(f"Cover: {image[1]}", flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            if args.cover:
                ap.error(f"invalid cover image: {exc}")
            print(f"Warning: EPUB cover could not be decoded; continuing without it ({exc})", file=sys.stderr)

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    checking = args.audit or args.audio_checks
    report_suffix = "audit.json" if args.audit else "checks.json"
    audit_python = None
    if args.audio_checks and not args.audit and not find_spec("scipy"):
        ap.error("Audio checks need scipy in the render environment. See docs/INSTALL.md.")
    if args.audit:
        root = Path(__file__).resolve().parent
        local_python = next((p for p in (root / ".venv-audit" / "bin" / "python", root / ".venv" / "bin" / "python") if p.is_file()),
                            root / ".venv-audit" / "bin" / "python")
        audit_python = args.audit_python or (sys.executable if find_spec("faster_whisper") else str(local_python))
        if not shutil.which(audit_python):
            ap.error("audit Python not found; install requirements-audit.txt or pass --audit-python")
        check = subprocess.run([audit_python, "-c", "import faster_whisper, scipy, soundfile"],
                               capture_output=True)
        if check.returncode:
            ap.error("audit Python needs requirements-audit.txt; pass --audit-python to select its environment")
    reference_text = None
    reference_hash = None
    text_mode = args.qwen_base_text_mode or "full"
    if args.qwen_reference:
        try:
            reference_hash = hashlib.sha256(args.qwen_reference.read_bytes()).hexdigest()
            transcript_path = args.qwen_reference_text or args.qwen_reference.with_suffix(".txt")
            reference_text = transcript_path.read_text(encoding="utf-8-sig").strip()
            if not reference_text:
                raise ValueError("reference transcript is empty")
        except (OSError, ValueError) as exc:
            ap.error(f"invalid Qwen reference or transcript: {exc}")
    fish_seed = 342 if args.fish_seed is None else args.fish_seed
    fish_executable = fish_model = None
    if args.engine in ("vox", "fish"):
        reference_hash = hashlib.sha256(Path(args.voice).read_bytes()).hexdigest()
    if args.vox_reference_text:
        try:
            reference_text = args.vox_reference_text.read_text(encoding="utf-8-sig").strip()
            if not reference_text:
                raise ValueError("reference transcript is empty")
        except (OSError, ValueError) as exc:
            ap.error(f"invalid Vox reference transcript: {exc}")
    if args.engine == "fish":
        try:
            transcript = args.fish_reference_text or Path(args.voice).with_suffix(".txt")
            reference_text = transcript.read_text(encoding="utf-8-sig").strip()
            if not reference_text:
                raise ValueError("reference transcript is empty")
            fish_executable, fish_model = find_fish_runtime(args.audiocpp, args.fish_model)
        except (OSError, ValueError) as exc:
            ap.error(f"invalid Fish reference/runtime: {exc}")
    voice = args.qwen_reference.stem if args.qwen_reference else (args.voice or DEFAULT_VOICES.get(args.engine, "default"))
    lang = args.lang or (voice[0] if args.engine == "kokoro" else "English" if args.engine == "qwen" else "auto" if args.engine in ("vox", "fish") else "english")
    style = None if args.qwen_reference else (args.style if args.style is not None else (QWEN_STYLE if args.engine == "qwen" else None))
    try:
        if args.engine == "adapter":
            from adapter_api import AdapterConfig, load_adapter
            adapter_source = args.adapter.read_bytes()
            release = "adapter-v1 " + hashlib.sha256(adapter_source).hexdigest()
            device = args.device
        elif args.engine == "qwen-cpp":
            import qwen_cpp
            cpp = qwen_cpp.resolve(args)
            release, device, lang = cpp.version, "vulkan", "English"
        elif args.engine == "fish":
            release = audio_cpp_version(fish_executable)
            device = args.fish_backend or (args.device if args.device != "auto" else "vulkan")
        else:
            if args.fast:
                release = f"faster-qwen3-tts {version('faster-qwen3-tts')} / qwen-tts-hf {version('qwen-tts-hf')}"
            else:
                release = engine_version(args.engine)
            device = resolve_device(args.engine, args.device)
        precision = qwen_precision(device, args.qwen_dtype) if args.engine == "qwen" else None
        decoder = qwen_decoder_device(device, precision, args.qwen_decoder) if args.engine == "qwen" else None
        if args.engine == "qwen-cpp":
            precision, decoder, text_mode = "Q8_0 v2", "audio.cpp", "icl"
        if args.engine == "vox":
            precision = vox_precision(device, args.vox_dtype)
    except PackageNotFoundError:
        ap.error(f"{args.engine} is not installed; see docs/INSTALL.md for engine setup")
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        ap.error(str(exc))

    limit = args.chunk_chars or {"kokoro": 320, "pocket": 400, "adapter": 400, "qwen-cpp": 450}.get(args.engine, 550)
    sample_rate = args.adapter_rate if args.engine == "adapter" else engine_sample_rate(args.engine)

    def render_name(mode):
        book_name = safe_name(path.stem)
        if args.preview is not None:
            label = Path(voice).stem if args.engine in ("vox", "fish") else voice
            book_name += f"_preview_{args.chapter or 1}_{args.preview}_{args.engine}_{safe_name(label)}"
            if args.engine in ("qwen", "qwen-cpp", "vox", "fish"):
                book_name += "_" + cache_key({
                    "style": style, "precision": precision, "decoder": decoder,
                    "reference": reference_hash, "transcript": reference_text, "text_mode": mode,
                    "speed": args.speed, "chunk_chars": limit, "continuous_context": args.continuous_context,
                    "fish_model": fish_model, "fish_seed": fish_seed,
                })[:8]
        elif args.chapter is not None:
            book_name += f"_chapter_{args.chapter}"
        if args.qwen_size == "0.6b":
            book_name += "_06b"
        if args.fast:
            book_name += "_fast"
        return book_name

    out_dir = Path(args.out)
    # Namespace cached audio by *all* synthesis-affecting settings and source.
    settings = {
        "cache_version": 3, "sample_rate": sample_rate, "source": hashlib.sha256(path.read_bytes()).hexdigest(),
        "engine": args.engine, "engine_version": release, "voice": voice, "lang": lang,
        "device": device, "speed": args.speed, "unwrap": not args.no_unwrap,
        "chunk_chars": limit, "paragraph_pause": args.paragraph_pause, "continuous_context": args.continuous_context,
        "sentence_pause": args.sentence_pause, "pronunciations": replacements,
        "preview": args.preview, "chapter": args.chapter,
    }
    if epub_book is not None:
        settings["epub_text_extraction"] = extraction
    elif source_report.changed:
        settings["txt_text_extraction"] = "source-preserving-v1"
    if replacements:
        # Source-first chunking keeps pronunciation replacements paired to
        # their original text; don't reuse a pre-change pronunciation cache.
        settings["pronunciation_chunking"] = "source-first-v1"
    if args.engine == "adapter":
        settings.update(model=args.adapter_model, style=style)
    if args.engine == "qwen-cpp":
        settings.update(model=qwen_cpp.GGUF, audio_cpp=cpp.identity(), precision=precision, decoder=decoder,
                        reference=reference_hash, reference_text=reference_text, text_mode=text_mode)
    if args.engine not in ("kokoro", "adapter") and args.speed != 1:
        settings["tempo_filter"] = tempo_filter(args.speed)
    if args.engine == "qwen":
        base_model = QWEN_SMALL_MODEL if args.qwen_size == "0.6b" else QWEN_BASE_MODEL
        settings.update(model=base_model if args.qwen_reference else QWEN_MODEL,
                        style=style, precision=precision, decoder=decoder,
                        reference=reference_hash, reference_text=reference_text, text_mode=text_mode)
    if args.engine == "vox":
        settings.update(model=VOX_MODEL, style=style, precision=precision, reference=reference_hash,
                        reference_text=reference_text)
    if args.engine == "fish":
        model_stat = Path(fish_model).stat()
        settings.update(model=fish_model, model_blob=str(Path(fish_model).resolve()),
                        model_size=model_stat.st_size, model_mtime_ns=model_stat.st_mtime_ns,
                        reference=reference_hash, reference_text=reference_text, style=style,
                        seed=fish_seed, backend=device, codec_window_frames=32)
    # Local reference/voice data can change without its path changing.
    for candidate in (voice.split(",") if args.engine == "kokoro" else [voice]):
        if Path(candidate).is_file():
            settings.setdefault("voice_files", {})[candidate] = hashlib.sha256(Path(candidate).read_bytes()).hexdigest()
    cache_root = args.cache_dir or out_dir
    book_name = render_name(text_mode)
    chapters_dir = cache_root / f"_chapters_{book_name}" / cache_key(settings)
    if args.fast and args.qwen_base_text_mode is None and not chapters_dir.exists():
        # A bare launcher command used to select incremental text. Only
        # resume an exact match. Explicit modes always select their own cache.
        previous = {**settings, "text_mode": "streaming"}
        previous_name = render_name("streaming")
        previous_dir = cache_root / f"_chapters_{previous_name}" / cache_key(previous)
        if (previous_dir / "settings.json").is_file():
            try:
                saved = json.loads((previous_dir / "settings.json").read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                ap.error(f"Cannot verify earlier Faster-Qwen cache: {exc}")
            if saved == previous:
                settings, book_name, chapters_dir = previous, previous_name, previous_dir
                text_mode = "streaming"
                print("Using existing Faster-Qwen streaming cache. Use --qwen-base-text-mode full for a new render.")
    full_book = args.preview is None and args.chapter is None
    library_book = args.library and full_book
    export_name = metadata.stem if library_book else book_name
    index_name = f"{export_name}.{args.format}{'.split' if args.split else ''}.sync.json"
    folder = metadata.output_folder(out_dir, args.library_layout, index_name) if library_book else None
    relative = folder or (Path("previews") if args.library else Path())
    destination = out_dir / relative
    report_dir = Path("reports") if args.library else Path()
    if chapters_dir.is_symlink() or chapters_dir.parent.is_symlink():
        ap.error("choose a cache root without symlinks inside the book cache")
    if out_dir.resolve().is_relative_to(chapters_dir.resolve()):
        ap.error("the output directory must be outside the matching render cache")
    preserve_lines = args.no_unwrap and path.suffix.lower() == ".txt"
    jobs = [ChapterJob(chapters_dir / f"{i:04d}_{safe_name(name)}.wav",
                       chapters_dir / f"segments_{i:04d}",
                       narration_chunks(body, replacements, limit, args.paragraph_pause, args.sentence_pause,
                                        preserve_lines=preserve_lines, continuous_context=args.continuous_context),
                       paragraph_pause=args.paragraph_pause, sentence_pause=args.sentence_pause,
                       replacements=replacements, preserve_lines=preserve_lines)
            for i, (name, body) in enumerate(chapters, 1)]
    old_cache = None
    if args.reuse_cpu_cache:
        try:
            old_cache = legacy_cpu_cache(chapters_dir, settings)
        except ValueError as exc:
            ap.error(str(exc))
    if args.cache_status:
        try:
            active_jobs(chapters_dir, jobs, chapters, settings)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            ap.error(f"Invalid chapter selection: {exc}")
        status = cache_status(jobs, chapters_dir, sample_rate, old_cache)
        print(f"Cache: {chapters_dir}")
        if old_cache:
            print(f"Matching CPU cache: {old_cache}")
        print(f"{status['completed_chapters']}/{status['chapters']} complete chapters; "
              f"{status['audio_segments']} segments already audio, "
              f"{status['token_only_segments']} token-only, {status['missing_segments']} need synthesis")
        if old_cache:
            print(f"{status['reusable_wavs']} validated WAV files available for reuse (no files changed)")
        return 0
    track_names = [f"{index:04d}_{safe_name(name)}.{args.format}" for index, (name, _) in enumerate(chapters, 1)]
    audio_names = set(track_names) if args.split else {f"{export_name}.{args.format}"}
    if args.split and full_book and not folder:
        audio_names = {f"{book_name}/{name}" for name in track_names}
    render_key = chapters_dir.name if full_book and args.sync_text else None
    book_cache = chapters_dir
    verified_legacy = None
    if chapter_number is not None:
        preview_name = f"{book_name}_{chapters_dir.name[:8]}_chapter_{chapter_number}_retake"
        preview_file = out_dir / "previews" / (preview_name + ".wav")
        compact_previews = args.compact_cache and args.keep_cache is None and (book_cache / ".compact").is_file()
    resources = [chapters_dir, destination if folder else destination / export_name]
    if old_cache:
        resources.append(old_cache)
    try:
        lock_paths(stack, resources, check_only=args.preflight)
        active = active_jobs(book_cache, jobs, chapters, settings)
        if chapter_number is not None:
            repair = ChapterRetake(book_cache, destination / index_name, chapter_number,
                                   jobs, chapters, settings, active, audio_names)
            if repair.legacy:
                verified_legacy = repair.base
            if args.accept_chapter:
                active = repair.accept(jobs, preview_file)
                if args.split:
                    # Other tracks are copied byte-for-byte and may have legacy tags.
                    for (name, _), label in zip(chapters, repair.published_titles):
                        source_report.titles[name] = label
                previous_report = out_dir / report_dir / f"{book_name}.{args.engine}.{render_key[:8]}.audit.json"
                if not args.audit and previous_report.is_file():
                    raise ValueError("Use --audit to refresh the existing book's audit report.")
                if (not args.split and args.format == "m4b"
                        and (destination / f"{export_name}.readalong.epub").is_file()):
                    args.readalong_epub = True
                    args.readalong_language = args.readalong_language or metadata.language or "en"
            else:
                rules = (load_pronunciations(args.chapter_pronunciations)
                         if args.chapter_pronunciations else active.get(str(chapter_number), {}).get("rules", {}))
                jobs = [repair.preview(rules)]
                chapters = [chapters[chapter_number - 1]]
                chapters_dir = jobs[0].target.parent
                # Preview the exact lossless chapter and keep its token and
                # segment checkpoints isolated until the listener accepts.
                args.format, args.split, args.keep_cache = "wav", True, True
                args.sync_text = args.readalong_epub = False
                full_book, folder = False, None
                relative, destination = Path("previews"), preview_file.parent
                export_name = book_name = preview_name
                cover_data = None
            old_cache = None
        if folder:
            check_destination(out_dir, folder, index_name, settings["source"], audio_names, render_key,
                              verified_legacy=verified_legacy)
        # Chapter acceptance may enable a read-along export. Record the effective
        # export options separately so they never invalidate speech checkpoints.
        if render_key:
            export_settings = {
                "format": args.format, "split": args.split, "bitrate": args.bitrate,
                "title": book_title, "author": book_author,
                "cover": hashlib.sha256(cover_data).hexdigest() if cover_data else None,
                "readalong": args.readalong_language if args.readalong_epub else None,
                **({"audit_language": args.audit_language} if args.audit_language else {}),
                "audit": (args.audit_model or "large-v3") if args.audit else
                         ("audio-checks" if args.audio_checks else None),
            }
            export_key = cache_key(export_settings)
        # A private sidecar keeps legacy cache keys and published sync files stable.
        environment = environments.receipt(settings, audit_python, args)
        saved_environment = book_cache / "runtime.json"
        if saved_environment.exists():
            saved = environments.read(saved_environment)
            if args.cached_only:
                environment["synthesis"] = saved["synthesis"]
            else:
                environments.compatible(saved, environment)
        if batch_job is not None:
            batch_job.result["environment"] = environment
            if batch_job.planned and batch_job.planned.get("environment", environment) != environment:
                raise ValueError("Environment changed after preflight. Restore the saved runtime.")
            report_base = f"{book_name}.{args.engine}.{render_key[:8]}"
            audit_path = out_dir / report_dir / f"{report_base}.{report_suffix}"
            # A previous full default audit already included the acoustic checks.
            # Preserve the actual edition key when skipping that publication.
            index = destination / index_name
            if args.audio_checks and not args.audit and index.is_file() and not index.is_symlink():
                full_key = cache_key({**export_settings, "audit": "large-v3"})
                if environments.read(index)["source"].get("export_key") == full_key:
                    export_key = full_key
                    audit_path = out_dir / report_dir / f"{report_base}.audit.json"
            if batch_job.check(args, destination / index_name, audio_names, settings["source"],
                               render_key, export_key, export_name, audit_path, bool(cover_data)):
                return 0
        labeled = [(source_report.titles[name], body) for name, body in chapters]
        estimate = preflight(args, labeled, metadata, settings, jobs, chapters_dir, old_cache, destination, path)
        if batch_job is not None:
            batch_job.result.update(estimate)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        ap.error(str(exc))
    if args.preflight:
        return 0
    if args.library:
        report_path = out_dir / report_dir / f"{safe_name(path.stem)}.{settings['source'][:12]}.import.json"
        try:
            source_report.save(report_path, import_data)
        except (ValueError, OSError) as exc:
            ap.error(f"Cannot save import report: {exc}")
        print(f"Import report: {report_path}")
    if args.regen_chapter:
        repair.start()
    if old_cache:
        try:
            reused = reuse_cpu_audio(jobs, chapters_dir, old_cache, sample_rate)
        except OSError as exc:
            ap.error(f"CPU cache import failed: {exc}")
        print(f"Reused {reused} validated CPU-decoded WAVs; original cache unchanged", flush=True)
    compact_marker = chapters_dir / ".compact"
    compact = args.compact_cache and args.keep_cache is None and decoder == "staged" and not args.cached_only
    if args.cached_only:
        missing = [job for job in jobs if not valid_wav(job.target, sample_rate)]
        if missing:
            ap.error(f"cached-only export needs {len(missing)} more chapter(s); rerun original render with --keep-cache to decode any retained tokens")
    out_dir.mkdir(parents=True, exist_ok=True)
    is_new = not chapters_dir.exists()
    chapters_dir.mkdir(parents=True, exist_ok=True)
    if compact and is_new and old_cache is None:
        compact_marker.touch()
    compact = compact and compact_marker.exists()
    if not args.cached_only and not args.regen_chapter:
        environments.save(saved_environment, environment)
    if chapter_number is None:
        (chapters_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    work_dir = repair.job.target.parent if args.accept_chapter else chapters_dir
    cover_path = None
    if cover_data:
        cover_path = work_dir / "cover.jpg"
        cover_path.write_bytes(cover_data)
    epub_book = None

    print(f"{len(chapters)} chapter(s)  |  {args.engine} {release.splitlines()[0]}  |  {voice}  |  {device}")
    wav_paths, durations, titles, audit_entries, timed_chapters = [], [], [], [], []
    engine = None
    needs_review = False
    started = time.monotonic()
    try:
        if decoder == "staged" and not args.cached_only:
            def make_talker():
                if args.accept_chapter:
                    raise ValueError("Cannot accept a chapter if other speech needs synthesis")
                talker = load_engine("qwen", voice, lang, args.speed, device, style, precision, "cpu",
                                     str(args.qwen_reference) if args.qwen_reference else None,
                                     reference_text, text_mode, base_model=base_model)
                if args.fast:
                    from qwen_fast import GraphTalker
                    return GraphTalker(talker)
                return talker
            prepare_audio(jobs, sample_rate, make_talker,
                          lambda: QwenGpuDecoder(settings["model"], precision, args.speed))
        for i, ((name, body), job) in enumerate(zip(chapters, jobs), 1):
            chunks, wav_path, segment_dir = job.chunks, job.target, job.segments
            paths = None
            if decoder == "staged":
                waves = job.waves()
                paths = [wav for wav, _ in waves]
                chunks = [chunk for _, chunk in waves]
            title = source_report.titles[name]
            print(f"[{i}/{len(chapters)}] {title} ({len(chunks)} segments)", flush=True)
            if decoder != "staged" and not args.accept_chapter and not valid_wav(wav_path, sample_rate) and engine is None:
                print(f"  Loading {args.engine} on {device}...", flush=True)
                if args.engine == "qwen":
                    style_label = "(reference voice)" if args.qwen_reference else (style or "(model default)")
                    print(f"  Narration style: {style_label} | {precision}, decoder={decoder}", flush=True)
                    engine = load_engine(args.engine, voice, lang, args.speed, device, style, precision, decoder,
                                         str(args.qwen_reference) if args.qwen_reference else None, reference_text, text_mode)
                elif args.engine == "qwen-cpp":
                    engine = qwen_cpp.QwenCpp(cpp, args.qwen_reference, reference_text)
                    stack.callback(engine.close)
                elif args.engine == "vox":
                    engine = load_engine(args.engine, voice, lang, args.speed, device, style, precision,
                                         reference_text=reference_text)
                elif args.engine == "adapter":
                    config = AdapterConfig(args.adapter_model, voice, lang, device, sample_rate,
                                           args.speed, style, args.offline)
                    engine = load_adapter(args.adapter, adapter_source, config)
                elif args.engine == "fish":
                    engine = FishEngine(fish_executable, fish_model, voice, reference_text,
                                        args.speed, device, style, fish_seed)
                else:
                    engine = load_engine(args.engine, voice, lang, args.speed, device)
            def progress(done, total, cached):
                print(f"\r  {done}/{total} segments{' (cached)' if cached else '         '}", end="", flush=True)
            dur = render_chapter(engine, chunks, wav_path, segment_dir,
                                 sample_rate, progress, paths=paths)
            if after_chapter:
                after_chapter(i)
            print(f"\n  {dur/60:.1f} minutes of audio")
            wav_paths.append(wav_path)
            durations.append(dur)
            titles.append(title)
            if checking or args.sync_text:
                entries = chapter_audit_entries(chunks, wav_path, segment_dir, sample_rate, titles[-1], paths=paths)
                timed_chapters.append(entries)
                if checking:
                    audit_entries.extend(entries)

        if args.engine == "qwen-cpp" and engine is not None:
            engine.close()
        if checking:
            # Release the TTS model before either kind of audio check.
            engine = None
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            report_path = work_dir / f"{book_name}.{args.engine}.{cache_key(settings)[:8]}.{report_suffix}"
            if args.audit:
                manifest = work_dir / "audit-manifest.json"
                manifest.write_text(json.dumps(audit_entries, ensure_ascii=False, indent=2), encoding="utf-8")
                command = [audit_python, str(Path(__file__).with_name("audit_audio.py").resolve()),
                           "--manifest", str(manifest), "--out", str(report_path),
                           "--model", args.audit_model or "large-v3", "--cache", str(book_cache / "audit-cache"),
                           "--device", args.audit_device or "auto"]
                if args.audit_language:
                    command.extend(["--language", args.audit_language])
                if args.offline:
                    command.append("--offline")
                print("\nVerifying generated speech (local transcription, not pronunciation scoring)...", flush=True)
                subprocess.run(command, check=True)
                report = json.loads(report_path.read_text(encoding="utf-8"))
            else:
                from audit_audio import audio_checks
                print("Checking audio for replays, silence and volume changes...", flush=True)
                report = audio_checks(audit_entries, show_progress=True)
                environments.save(report_path, report)
            audit_summary = report["summary"]
            warnings_to_hear = report.get("listening_warnings", [])
            if warnings_to_hear:
                print(f"Listening check: {len(warnings_to_hear)} possible volume or silence issues. "
                      f"See listening_warnings in {report_path.name}.")
                for cue in warnings_to_hear[:5]:
                    detail = (f"{cue['difference_db']:+.1f} dB from typical level" if cue["type"] == "level_outlier"
                              else f"{cue['duration_seconds']:.1f}s quiet")
                    print(f"  {cue['chapter']} at {cue['start_seconds']:.1f}s — {detail}")
            if audit_summary["review"]:
                needs_review = True
                issue = "text discrepancies or repeated audio" if args.audit else "repeated audio"
                print(f"Warning: {audit_summary['review']} segment(s) have possible {issue}. "
                      f"The audio will be kept; review the timestamps in {report_path.name}.", file=sys.stderr, flush=True)

        print(f"\nEncoding {args.format} output...")
        with ExitStack() as publication, staged_exports(out_dir, folder) as scratch:
            stage = scratch / relative
            stage.mkdir(parents=True, exist_ok=True)
            if args.library and full_book:
                environments.save(scratch / report_dir / f"{book_name}.{render_key or book_cache.name}.runtime.json",
                                  {**environment, "source_sha256": settings["source"], "render_key": render_key})
            if checking:
                (scratch / report_dir).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(report_path, scratch / report_dir / report_path.name)
            encoded_paths = []
            if args.split:
                split_dir = stage / book_name if full_book and not folder else stage
                split_dir.mkdir(parents=True, exist_ok=True)
                for index, wav_path in enumerate(wav_paths, 1):
                    out_path = split_dir / (track_names[index - 1] if full_book else f"{book_name}.{args.format}")
                    if args.accept_chapter and index != args.accept_chapter:
                        shutil.copyfile(out_dir / out_path.relative_to(scratch), out_path)
                    elif args.format == "wav":
                        shutil.copyfile(wav_path, out_path)
                    else:
                        codec = "libmp3lame" if args.format == "mp3" else "aac"
                        tags = ["-metadata", f"title={titles[index - 1]}", "-metadata", f"album={book_title}",
                                "-metadata", f"track={index}/{len(chapters)}", "-metadata", "genre=Audiobook"]
                        if book_author:
                            tags += ["-metadata", f"artist={book_author}"]
                        cover_args = ["-i", str(cover_path), "-map", "0:a:0", *cover_attachment(1)] if cover_path else []
                        mux_args = ["-id3v2_version", "3"] if args.format == "mp3" else ["-movflags", "+faststart", "-metadata", "media_type=2"]
                        run_ffmpeg(["-i", str(wav_path), *cover_args, "-codec:a", codec, "-b:a", f"{args.bitrate}k", *mux_args, *tags, str(out_path)])
                    encoded_paths.append(out_path)
                    print(f"  -> {out_path.name}")
            else:
                out_path = stage / f"{export_name}.{args.format}"
                concat_chapters(wav_paths, titles, durations, args.format, out_path, work_dir,
                                args.bitrate, book_title, book_author, cover_path)
                encoded_paths.append(out_path)
                print(f"  -> {out_path.name}")
            print("Validating encoded audio...", flush=True)
            for pos, encoded in enumerate(encoded_paths):
                validate_audio(encoded, durations[pos] if args.split else sum(durations), sample_rate,
                               titles[pos] if args.split else book_title, book_author, cover_path,
                               list(zip(titles, durations)) if args.format == "m4b" and not args.split else ())
            if args.sync_text:
                readalong = None
                index_path = stage / index_name
                source_info = {"filename": path.name, "sha256": settings["source"]}
                if render_key:
                    source_info["render_key"] = render_key
                    source_info["export_key"] = export_key
                if active:
                    source_info["chapter_takes"] = {n: take["id"] for n, take in active.items()}
                export_sync(index_path, encoded_paths, titles, [body for _, body in chapters],
                            durations, timed_chapters, split=args.split, fmt=args.format,
                            title=book_title, author=book_author,
                            source=source_info)
                print(f"  -> {index_path.name} + WebVTT timed text")
                if args.readalong_epub:
                    from export_readalong import export_readalong
                    readalong = export_readalong(index_path, stage / f"{export_name}.readalong.epub",
                                                 args.readalong_language)
                    print(f"  -> {readalong.name} (EPUB Media Overlays)")
                validate_companions(index_path, encoded_paths, durations, readalong)
            if folder:
                metadata.write_companions(stage, path, settings["source"], cover_data)
                check_destination(out_dir, folder, index_name, settings["source"], audio_names, render_key,
                                  verified_legacy=verified_legacy)
            if args.accept_chapter:
                publication.enter_context(repair.activate(active))
        if args.regen_chapter:
            repair.ready(preview_file, compactable=compact_previews and not needs_review)
            if compact_previews:
                try:
                    repair.compact_previous()
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f"Preview ready. Previous take cleanup skipped: {exc}", file=sys.stderr)
            print(f"Listen to chapter {chapter_number}: {preview_file.resolve()}")
            print(f"To publish it, replace --regen-chapter {chapter_number} with --accept-chapter {chapter_number} "
                  "and omit --chapter-pronunciations.")
        elif args.accept_chapter:
            print(f"Accepted chapter {chapter_number} and rebuilt the book.")
    except KeyboardInterrupt:
        print(f"\nInterrupted. Completed checkpoints saved in {chapters_dir}", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}\nCompleted checkpoints saved in {chapters_dir}", file=sys.stderr)
        if batch_job is not None:
            batch_job.result["error"] = str(exc)
        if args.engine == "qwen" and "out of memory" in str(exc).lower():
            print("Resume with the same synthesis settings after freeing GPU memory.", file=sys.stderr)
            if batch_job is None:
                print(shlex.join([sys.executable, *sys.argv]), file=sys.stderr)
        return 1

    if checking:
        print(f"Audio report: {out_dir / report_dir / report_path.name}")
    if compact and not needs_review:
        try:
            freed = compact_cache(jobs, sample_rate)
            print(f"Compacted cache, freed {freed / 1024**2:.1f} MiB. Retained tokens: {chapters_dir}")
            print("To rebuild lossless WAVs, run the original book command with --keep-cache.")
        except OSError as exc:
            print(f"Export succeeded. Cache cleanup incomplete: {exc}", file=sys.stderr)
    elif needs_review or args.keep_cache or args.cached_only or args.accept_chapter or (args.compact_cache and args.keep_cache is None):
        print(f"Saved reusable chapter audio: {chapters_dir}")
    else:
        try:
            shutil.rmtree(chapters_dir)
            if not any(chapters_dir.parent.iterdir()):
                chapters_dir.parent.rmdir()
        except OSError as exc:
            print(f"Export succeeded. Cache cleanup incomplete: {exc}", file=sys.stderr)
    elapsed = time.monotonic() - started
    print(f"\nDone: {sum(durations)/60:.1f} min audio in {elapsed:.1f}s ({sum(durations)/max(elapsed, .001):.1f}x realtime)")
    print(f"Output: {destination.resolve()}")
    if batch_job is not None:
        batch_job.result["status"] = "completed"
        if checking:
            batch_job.audit_result(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
