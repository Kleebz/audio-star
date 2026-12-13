"""Validate a complete render in scratch space before publishing or pruning WAVs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import wave
import zipfile
from contextlib import contextmanager
from pathlib import Path

from sync_text import webvtt


@contextmanager
def staged_exports(destination: Path, book_folder: Path | None = None):
    """Stage on the destination filesystem. Restore prior files on a publish error."""
    with tempfile.TemporaryDirectory(prefix=".audio-star-", dir=destination) as temp:
        root = Path(temp)
        stage = root / "new"
        stage.mkdir()
        yield stage
        book = stage / book_folder if book_folder else None
        publish = destination / book_folder if book_folder else None
        # For a new book, publish the complete directory in one rename.
        # For a re-export keep server-managed files and roll back file changes.
        new_book = book is not None and not publish.exists()
        saved = []
        try:
            for path in sorted(stage.rglob("*")):
                if path.is_dir() or (new_book and book in path.parents):
                    continue
                target = destination / path.relative_to(stage)
                if not target.parent.resolve().is_relative_to(destination.resolve()):
                    raise ValueError(f"Export directory outside output root: {target.parent}")
                target.parent.mkdir(parents=True, exist_ok=True)
                previous = None
                if target.exists() or target.is_symlink():
                    previous = root / f"previous-{len(saved)}"
                    try:
                        os.link(target, previous, follow_symlinks=False)
                    except OSError:
                        # Removable and network volumes may lack hard links.
                        shutil.copyfile(target, previous, follow_symlinks=False)
                saved.append((target, previous))
                path.replace(target)
            if new_book:
                if not publish.parent.resolve().is_relative_to(destination.resolve()):
                    raise ValueError("Book folder escapes output root")
                publish.parent.mkdir(parents=True, exist_ok=True)
                book.rename(publish)
        except BaseException:
            for target, previous in reversed(saved):
                if previous is None:
                    target.unlink(missing_ok=True)
                else:
                    previous.replace(target)
            raise


def validate_audio(path, seconds, rate, title, author, cover, chapters=(), *, original_sha256=None):
    """Check container structure and decode all frames before releasing checkpoints."""
    if path.suffix == ".wav":
        with wave.open(str(path), "rb") as f:
            if (f.getframerate() != rate or f.getnchannels() != 1 or
                    abs(f.getnframes() / rate - seconds) > .001):
                raise ValueError(f"Unexpected WAV format or duration: {path.name}")
            f.setpos(f.getnframes() - 1)
            if len(f.readframes(1)) != f.getsampwidth():
                raise ValueError(f"Truncated WAV: {path.name}")
        return
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_streams",
        "-show_format", "-show_chapters", str(path)]))
    audio = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    codec = "aac" if path.suffix == ".m4b" else "mp3"
    if (len(audio) != 1 or audio[0]["codec_name"] != codec or
            abs(float(audio[0]["duration"]) - seconds) > .15):
        raise ValueError(f"Unexpected codec or duration: {path.name}")
    tags = probe["format"].get("tags", {})
    if tags.get("title") != title or (author and tags.get("artist") != author):
        raise ValueError(f"Title or author missing from {path.name}")
    if cover and not any(s["disposition"].get("attached_pic") for s in probe["streams"]):
        raise ValueError(f"Cover missing from {path.name}")
    if chapters:
        if len(probe["chapters"]) != len(chapters):
            raise ValueError(f"Incorrect chapter count in {path.name}")
        offset = 0.
        for chapter, (name, duration) in zip(probe["chapters"], chapters):
            if (chapter["tags"].get("title") != name or
                    abs(float(chapter["start_time"]) - offset) > .002 or
                    abs(float(chapter["end_time"]) - offset - duration) > .002):
                raise ValueError(f"Invalid chapter marker for {name}")
            offset += duration
    if original_sha256:
        # An existing export already has a digest for its complete audio file.
        from library_output import digest
        if digest(path) != original_sha256:
            raise ValueError("Audio checksum differs from the original sync index")
        return
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-threads", "1",
                    "-i", str(path), "-map", "0:a:0", "-f", "null", "-"], check=True)


def validate_companions(index_path, paths, durations, readalong=None):
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if (len(data["audio"]) != len(paths) or len(data["chapters"]) != len(durations)
            or data["duration_ms"] != round(sum(durations) * 1000)):
        raise ValueError("Inconsistent synchronized text duration or chapter count")
    offset = 0.
    for i, (chapter, duration) in enumerate(zip(data["chapters"], durations)):
        resource = data["audio"][i if len(paths) > 1 else 0]
        if (chapter["start_ms"] != round(offset * 1000) or
                chapter["end_ms"] != round((offset + duration) * 1000) or
                chapter["audio_href"] != resource["href"]):
            raise ValueError(f"Inconsistent chapter timeline: {chapter['id']}")
        offset += duration
    known = {item["href"] for item in data["audio"]}
    if any(cue["audio_href"] not in known for cue in data["segments"]):
        raise ValueError("Unknown audio reference in synchronized text")
    for item, path in zip(data["audio"], paths):
        cues = [s for s in data["segments"] if s["audio_href"] == item["href"]]
        if (not cues or index_path.parent / item["href"] != path
                or item["size_bytes"] != path.stat().st_size
                or (index_path.parent / item["webvtt_href"]).read_text(encoding="utf-8") != webvtt(cues)):
            raise ValueError(f"Missing or inconsistent timed text for {path.name}")
        end = 0
        for cue in cues:
            if not end <= cue["file_start_ms"] < cue["file_end_ms"] <= item["duration_ms"]:
                raise ValueError(f"Invalid cue bounds: {cue['id']}")
            end = cue["file_end_ms"]
    if readalong:
        with zipfile.ZipFile(readalong) as archive:
            if archive.testzip() or not {"EPUB/audio/book.m4a", "EPUB/package.opf"} <= set(archive.namelist()):
                raise ValueError("Incomplete readalong EPUB")
