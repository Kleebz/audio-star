"""Import a completed Audio-Star M4B with synced text into a new library folder."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from book_metadata import epub_cover, prepare_cover
from library_output import check_destination, digest, read_metadata
from preflight import lock_paths
from render_output import staged_exports, validate_audio, validate_companions


def organize(audio: Path, source: Path, out: Path, *, layout: str | None = None) -> Path:
    """Leave legacy files intact. Require the exact EPUB/TXT and synced export."""
    index = audio.with_name(audio.name + ".sync.json")
    vtt = audio.with_name(audio.name + ".vtt")
    data = json.loads(index.read_text(encoding="utf-8"))
    if (audio.suffix != ".m4b" or data["schema"] != "audio-star.sync" or data["version"] != 1
            or len(data["audio"]) != 1 or data["audio"][0]["href"] != audio.name
            or data["audio"][0]["webvtt_href"] != vtt.name or not data["audio"][0]["sha256"]):
        raise ValueError("Expected a single Audio-Star M4B with matching sync JSON and VTT")
    if digest(source) != data["source"]["sha256"]:
        raise ValueError("Source checksum differs from the original sync index")
    book = None
    if source.suffix.lower() == ".epub":
        from ebooklib import epub
        book = epub.read_epub(str(source))
    metadata = read_metadata(book, data["title"], data.get("author"))
    relative = metadata.output_folder(out, layout, metadata.stem + ".m4b.sync.json")
    folder = out / relative
    durations = [(c["end_ms"] - c["start_ms"]) / 1000 for c in data["chapters"]]
    validate_companions(index, [audio], durations)
    with ExitStack() as stack:
        lock_paths(stack, [folder])
        if folder.exists():
            raise ValueError(f"Refusing to replace existing library item: {folder}")
        check_destination(out, relative, index.name, data["source"]["sha256"], {audio.name})
        out.mkdir(parents=True, exist_ok=True)
        scratch = stack.enter_context(staged_exports(out, relative))
        stage = scratch / relative
        stage.mkdir(parents=True)
        target = stage / (metadata.stem + ".m4b")
        # Copy on write on filesystems supporting reflinks. Never share a writable inode.
        if not shutil.which("cp") or subprocess.run(
                ["cp", "--reflink=auto", "--", str(audio), str(target)], capture_output=True).returncode:
            shutil.copyfile(audio, target)
        item = data["audio"][0]
        validate_audio(target, data["duration_ms"] / 1000, None, metadata.title, metadata.author,
                       None, list(zip([c["title"] for c in data["chapters"]], durations)),
                       original_sha256=item["sha256"])
        item["href"] = target.name
        item["webvtt_href"] = target.name + ".vtt"
        for entry in data["chapters"] + data["segments"]:
            entry["audio_href"] = target.name
        shutil.copyfile(vtt, stage / item["webvtt_href"])
        new_index = stage / (target.name + ".sync.json")
        new_index.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        validate_companions(new_index, [target], durations)
        cover = None
        if book and (image := epub_cover(book)):
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / ("image" + Path(image[1]).suffix)
                src.write_bytes(image[0])
                cover = prepare_cover(src, Path(tmp) / "cover.jpg").read_bytes()
        metadata.write_companions(stage, source, data["source"]["sha256"], cover)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--library-layout", choices=("title", "author"),
                        help="use Title folders (default) or Author/[Series/]Title")
    args = parser.parse_args()
    try:
        print(f"Verified library copy: {organize(args.audio, args.source, args.out, layout=args.library_layout).resolve()}")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
