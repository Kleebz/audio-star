"""Run an offline Whisper audit on a finished Audio-Star M4B and its sync JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parent


def book_entries(book, chapter=None):
    """Read cue boundaries from the matching sidecar. Never follow paths inside it."""
    if book.suffix.lower() != ".m4b":
        raise ValueError("Choose a combined Audio-Star M4B.")
    data = json.loads(book.with_name(book.name + ".sync.json").read_text(encoding="utf-8"))
    if data["schema"] != "audio-star.sync" or data["version"] != 1 or len(data["audio"]) != 1:
        raise ValueError("Expected one audio track in an Audio-Star v1 sync file.")
    track = data["audio"][0]
    if track["href"] != book.name or track["size_bytes"] != book.stat().st_size:
        raise ValueError("The sync file does not match this M4B.")
    with book.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != track["sha256"]:
            raise ValueError("M4B checksum differs from its sync file.")
    chapters = data["chapters"]
    if chapter is not None and not 1 <= chapter <= len(chapters):
        raise ValueError(f"Choose a chapter from 1 to {len(chapters)}.")
    cues = iter(data["segments"])
    cue = next(cues, None)
    previous = 0
    entries = []
    for number, ch in enumerate(chapters, 1):
        start, end = ch["file_start_ms"], ch["file_end_ms"]
        if ch["audio_href"] != book.name or start != previous or end <= start:
            raise ValueError("Invalid chapter timeline.")
        count = 0
        while cue and cue["chapter_id"] == ch["id"]:
            a, b = cue["file_start_ms"], cue["file_end_ms"]
            if (cue["audio_href"] != book.name or type(a) is not int or type(b) is not int
                    or not previous <= a < b <= end):
                raise ValueError("Invalid or overlapping speech cues.")
            count += 1
            if chapter is None or chapter == number:
                entries.append(dict(chapter=ch["title"], chapter_number=number, segment=count,
                                    start_seconds=(a - start) / 1000, duration_seconds=(b - a) / 1000,
                                    file_start_ms=a, file_end_ms=b, source_text=cue["text"],
                                    expected=cue.get("spoken_text", cue["text"])))
            previous = b
            cue = next(cues, None)
        if not count:
            raise ValueError("A chapter has no synchronized speech cues.")
        previous = end
    if cue is not None or not entries or previous != track["duration_ms"]:
        raise ValueError("Incomplete or inconsistent synchronized text.")
    return entries


def extract(book, entries, folder):
    """Stream mono PCM from one FFmpeg process into temporary verification clips."""
    start = entries[0]["file_start_ms"]
    end = entries[-1]["file_end_ms"]
    if shutil.disk_usage(folder).free < (end - start) * 32 + len(entries) * 4096 + 64 * 2**20:
        raise ValueError("Insufficient temporary space. Try one chapter with --chapter N.")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", f"{start}ms",
           "-i", str(book.resolve()), "-map", "0:a:0", "-t", f"{end - start}ms",
           "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as child:
        def consume(ms, target=None):
            remaining = ms * 32
            while remaining:
                block = child.stdout.read(min(remaining, 65536))
                if not block:
                    raise ValueError("Audio ended before the final cue.")
                if target is not None:
                    target.writeframesraw(block)
                remaining -= len(block)

        try:
            previous = start
            for i, entry in enumerate(entries):
                consume(entry["file_start_ms"] - previous)
                path = folder / f"{i}.wav"
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", ""))
                    consume(entry["file_end_ms"] - entry["file_start_ms"], wav)
                previous = entry["file_end_ms"]
                entry["audio"] = str(path)
            child.stdout.read()
            if child.wait():
                raise ValueError("FFmpeg could not decode the book.")
        finally:
            if child.poll() is None:
                child.kill()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("book", type=Path)
    ap.add_argument("--chapter", type=int, help="check a single chapter, numbered from 1")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--language", choices=["en"], help="use English instead of automatic detection")
    args = ap.parse_args(argv)
    try:
        entries = book_entries(args.book, args.chapter)
        scratch = ROOT / ".cache" / "finished-book-audits"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            folder = Path(work)
            print(f"Preparing {len(entries)} speech clips from the finished M4B...", flush=True)
            extract(args.book, entries, folder)
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(entries), encoding="utf-8")
            reports = ROOT / "out" / "reports"
            reports.mkdir(parents=True, exist_ok=True)
            report = Path(tempfile.mkdtemp(prefix="finished-", dir=reports)) / "book.audit.json"
            cmd = [sys.executable, str(ROOT / "audit_audio.py"), "--manifest", str(manifest),
                   "--out", str(report), "--cache", str(scratch / "transcripts"), "--offline",
                   "--device", args.device, "--cpu-threads", "1"]
            if args.language:
                cmd.extend(["--language", args.language])
            code = subprocess.run(cmd).returncode
            if code == 0:
                print(f"Finished book report: {report}")
            return code
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
