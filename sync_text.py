"""Export synchronized source text without changing ordinary audiobook files.

The versioned JSON is an Audio-Star companion, not a standardized publication
manifest. WebVTT provides a standard timed-text representation for media players.
Timings are exact synthesis-segment boundaries, not word-level alignments.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path


def timestamp(milliseconds: int) -> str:
    seconds, ms = divmod(milliseconds, 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02d}:{minute:02d}:{sec:02d}.{ms:03d}"


def webvtt(segments: list[dict]) -> str:
    lines = ["WEBVTT", ""]
    for segment in segments:
        # WebVTT blank lines delimit cues, so retain paragraph separation in
        # JSON and use single line breaks for the timed-text representation.
        text = html.escape(re.sub(r"\n\s*\n", "\n", segment["text"]), quote=False)
        lines += [segment["id"],
                  f"{timestamp(segment['file_start_ms'])} --> {timestamp(segment['file_end_ms'])}",
                  text, ""]
    return "\n".join(lines) + "\n"


def atomic_text(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def export_sync(out_path: Path, audio_paths: list[Path], titles: list[str],
                bodies: list[str], durations: list[float], timed_chapters: list[list[dict]],
                *, split: bool, fmt: str, title: str, author: str | None, source: dict) -> Path:
    """Write chapter/segment mappings with both absolute and per-file offsets."""
    if not (len(titles) == len(bodies) == len(durations) == len(timed_chapters)):
        raise ValueError("inconsistent chapter counts for synchronized text")
    if len(audio_paths) != (len(titles) if split else 1):
        raise ValueError("inconsistent audio resource count for synchronized text")
    total = sum(durations)
    audio = []
    for index, path in enumerate(audio_paths):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        audio.append({"href": path.relative_to(out_path.parent).as_posix(),
                      "media_type": {"m4b": "audio/mp4", "mp3": "audio/mpeg", "wav": "audio/wav"}[fmt],
                      "sha256": digest, "duration_ms": round((durations[index] if split else total) * 1000),
                      "size_bytes": path.stat().st_size})

    chapters, segments = [], []
    offset = 0.0
    for index, (chapter_title, body, duration, entries) in enumerate(zip(titles, bodies, durations, timed_chapters), 1):
        chapter_id = f"c{index:04d}"
        href = audio[index - 1 if split else 0]["href"]
        start_ms, end_ms = round(offset * 1000), round((offset + duration) * 1000)
        chapters.append({"id": chapter_id, "title": chapter_title, "text": body,
                         "start_ms": start_ms, "end_ms": end_ms, "audio_href": href,
                         "file_start_ms": 0 if split else start_ms,
                         "file_end_ms": round(duration * 1000) if split else end_ms})
        for number, entry in enumerate(entries, 1):
            start = entry["start_seconds"]
            end = min(duration, start + entry["duration_seconds"])
            absolute_start = round((offset + start) * 1000)
            absolute_end = round((offset + end) * 1000)
            segment = {"id": f"{chapter_id}-s{number:04d}", "chapter_id": chapter_id,
                       "start_ms": absolute_start, "end_ms": absolute_end,
                       "audio_href": href, "file_start_ms": round(start * 1000) if split else absolute_start,
                       "file_end_ms": round(end * 1000) if split else absolute_end,
                       "granularity": "chapter" if entry["segment"] is None else "synthesis-segment",
                       "text": entry["source_text"]}
            if entry["source_text"] != entry["expected"]:
                segment["spoken_text"] = entry["expected"]
            if segment["file_start_ms"] >= segment["file_end_ms"]:
                raise ValueError(f"invalid synchronization duration: {segment['id']}")
            segments.append(segment)
        offset += duration

    manifest = {"schema": "audio-star.sync", "version": 1, "title": title, "author": author,
                "source": source, "duration_ms": round(total * 1000), "audio": audio,
                "chapters": chapters, "segments": segments,
                "timing": {"unit": "milliseconds", "basis": "rendered PCM timeline",
                           "granularity": "synthesis segments (chapter fallback when segment cache is unavailable)",
                           "note": "Not word-aligned. For strict spoiler prevention, supply only segments ending at or before the playhead."}}
    for resource, path in zip(audio, audio_paths):
        # Each cue's times are relative to its own audio file, including split
        # exports; the JSON separately stores the complete-book timeline.
        cues = [s for s in segments if s["audio_href"] == resource["href"]]
        vtt = path.with_name(path.name + ".vtt")
        atomic_text(vtt, webvtt(cues))
        resource["webvtt_href"] = vtt.relative_to(out_path.parent).as_posix()
    atomic_text(out_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return out_path
