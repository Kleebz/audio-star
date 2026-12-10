"""Package a synchronized M4B as a reflowable EPUB 3 with media overlays.

This is an additional export, not a modification of the original EPUB. It
reuses AAC audio without re-encoding it and retains the extracted source text.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import subprocess
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from sync_text import timestamp

XML = '<?xml version="1.0" encoding="UTF-8"?>\n'
XHTML = 'xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"'
SMIL = 'xmlns="http://www.w3.org/ns/SMIL" xmlns:epub="http://www.idpf.org/2007/ops"'


def escaped(text: str) -> str:
    return html.escape(text, quote=True)


def clock(ms: int) -> str:
    return timestamp(ms)


def chapter_documents(chapter: dict, segments: list[dict], language: str) -> tuple[str, str]:
    """Create matched XHTML anchors and SMIL clips, retaining inter-segment pauses."""
    cid = chapter["id"]
    chapter_title = chapter["title"]
    if not segments or segments[0]["file_start_ms"] != chapter["file_start_ms"]:
        raise ValueError(f"chapter {cid} has incomplete synchronization")
    text_blocks, clips = [], []
    for i, segment in enumerate(segments):
        sid = segment["id"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", sid):
            raise ValueError(f"invalid segment ID: {sid}")
        paragraphs = re.split(r"\n\s*\n", segment["text"])
        blocks = []
        for p_index, paragraph in enumerate(paragraphs):
            is_heading = (i == 0 and p_index == 0 and
                          paragraph.rstrip(".?!").casefold() == chapter_title.casefold())
            tag = "h1" if is_heading else "p"
            blocks.append(f"<{tag}>{escaped(paragraph)}</{tag}>")
        text_blocks.append(f'<div id="{sid}">' + "".join(blocks) + "</div>")
        start, speech_end = segment["file_start_ms"], segment["file_end_ms"]
        # Media overlays play a sequence of clips; include the following
        # intentional silence so read-along sounds like the ordinary M4B.
        end = segments[i + 1]["file_start_ms"] if i + 1 < len(segments) else chapter["file_end_ms"]
        if not chapter["file_start_ms"] <= start < speech_end <= end <= chapter["file_end_ms"]:
            raise ValueError(f"invalid audio timing for {sid}")
        clips.append(f'<par id="par-{sid}"><text src="{cid}.xhtml#{sid}"/>'
                     f'<audio src="audio/book.m4a" clipBegin="{clock(start)}" clipEnd="{clock(end)}"/></par>')
    if not text_blocks[0].startswith(f'<div id="{segments[0]["id"]}"><h1>'):
        text_blocks.insert(0, f"<h1>{escaped(chapter_title)}</h1>")
    content = (XML + f'<html {XHTML} xml:lang="{escaped(language)}" lang="{escaped(language)}">'
               f'<head><title>{escaped(chapter_title)}</title><link rel="stylesheet" type="text/css" href="style.css"/></head>'
               f'<body><section id="{cid}" epub:type="chapter">' + "".join(text_blocks) + "</section></body></html>")
    overlay = (XML + f'<smil {SMIL} version="3.0"><body>'
               f'<seq id="seq-{cid}" epub:textref="{cid}.xhtml#{cid}" epub:type="chapter">'
               + "".join(clips) + "</seq></body></smil>")
    return content, overlay


def export_readalong(index_path: Path, output: Path, language: str = "en") -> Path:
    manifest = json.loads(index_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "audio-star.sync" or manifest.get("version") != 1:
        raise ValueError("unsupported synchronized text index")
    if len(manifest["audio"]) != 1 or manifest["audio"][0]["media_type"] != "audio/mp4":
        raise ValueError("read-along export requires the combined M4B sync index")
    resource = manifest["audio"][0]
    audio_path = (index_path.parent / resource["href"]).resolve()
    if not audio_path.is_relative_to(index_path.parent.resolve()):
        raise ValueError("audio file must be beside the sync index or in a subdirectory")
    if output.resolve() in (audio_path, index_path.resolve()):
        raise ValueError("EPUB output must not overwrite the audio or synchronization index")
    with audio_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != resource["sha256"]:
            raise ValueError("the audiobook does not match its synchronized text index")
    if not re.fullmatch(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*", language):
        raise ValueError("language must be a BCP 47 tag, e.g. en or en-US")

    title = escaped(manifest["title"])
    author = manifest.get("author")
    identifier = "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, resource["sha256"]))
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    items = ['<item id="navigation" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
             '<item id="stylesheet" href="style.css" media-type="text/css"/>',
             '<item id="audio" href="audio/book.m4a" media-type="audio/mp4"/>']
    metadata = [f'<dc:identifier id="book-id">{identifier}</dc:identifier>',
                f'<dc:title>{title}</dc:title>', f'<dc:language>{language}</dc:language>',
                f'<meta property="dcterms:modified">{modified}</meta>',
                f'<meta property="media:duration">{clock(manifest["duration_ms"])}</meta>',
                '<meta property="media:active-class">audio-star-active</meta>']
    if author:
        metadata.append(f'<dc:creator>{escaped(author)}</dc:creator>')
    spine, toc, documents = [], [], {}
    previous_end = 0
    for chapter in manifest["chapters"]:
        cid = chapter["id"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", cid) or cid in documents:
            raise ValueError("invalid or duplicate chapter ID")
        if chapter["audio_href"] != resource["href"] or chapter["file_start_ms"] != previous_end:
            raise ValueError(f"non-contiguous chapter timing: {cid}")
        previous_end = chapter["file_end_ms"]
        segments = [segment for segment in manifest["segments"] if segment["chapter_id"] == cid]
        if any(segment["audio_href"] != resource["href"] for segment in segments):
            raise ValueError(f"audio reference mismatch in {cid}")
        documents[cid] = chapter_documents(chapter, segments, language)
        items.extend([f'<item id="{cid}" href="{cid}.xhtml" media-type="application/xhtml+xml" media-overlay="{cid}-overlay"/>',
                      f'<item id="{cid}-overlay" href="{cid}.smil" media-type="application/smil+xml"/>'])
        metadata.append(f'<meta property="media:duration" refines="#{cid}-overlay">'
                        f'{clock(chapter["file_end_ms"] - chapter["file_start_ms"])}</meta>')
        spine.append(f'<itemref idref="{cid}"/>')
        toc.append(f'<li><a href="{cid}.xhtml">{escaped(chapter["title"])}</a></li>')
    if not documents or previous_end != manifest["duration_ms"]:
        raise ValueError("chapter timings do not cover the complete audio")
    nav = (XML + f'<html {XHTML} xml:lang="{language}" lang="{language}"><head><title>Contents</title></head>'
           '<body><nav epub:type="toc" id="toc"><h1>Contents</h1><ol>' + "".join(toc) + '</ol></nav></body></html>')
    container = (XML + '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                 '<rootfiles><rootfile full-path="EPUB/package.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            remuxed = Path(tmp) / "book.m4a"
            # Remove the M4B chapter track and use an EPUB core audio type.
            # Stream-copy AAC packets: no quality loss and no TTS model.
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(audio_path),
                            "-map", "0:a:0", "-c:a", "copy", "-map_metadata", "-1", "-map_chapters", "-1",
                            "-movflags", "+faststart", str(remuxed)], check=True)
            cover = Path(tmp) / "cover.jpg"
            # M4B cover art is optional. Preserve it in the EPUB manifest
            # when present, without adding an unspoken cover page to the spine.
            cover_result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(audio_path),
                                          "-map", "0:v:0", "-frames:v", "1", "-c:v", "mjpeg", "-q:v", "2",
                                          "-update", "1", str(cover)], capture_output=True)
            has_cover = cover_result.returncode == 0 and cover.is_file() and cover.stat().st_size > 0
            if has_cover:
                items.append('<item id="cover-image" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>')
            package = (XML + '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="book-id">'
                       '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">' + "".join(metadata) + '</metadata>'
                       '<manifest>' + "".join(items) + '</manifest><spine>' + "".join(spine) + '</spine></package>')
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
                archive.writestr("META-INF/container.xml", container)
                archive.writestr("EPUB/package.opf", package)
                archive.writestr("EPUB/nav.xhtml", nav)
                archive.writestr("EPUB/style.css", ".audio-star-active { background-color: #ffe9a8; color: #202020; }\n")
                if has_cover:
                    archive.write(cover, "EPUB/cover.jpg", compress_type=zipfile.ZIP_STORED)
                for cid, (content, overlay) in documents.items():
                    archive.writestr(f"EPUB/{cid}.xhtml", content)
                    archive.writestr(f"EPUB/{cid}.smil", overlay)
                archive.write(remuxed, "EPUB/audio/book.m4a", compress_type=zipfile.ZIP_STORED)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="Book.m4b.sync.json")
    parser.add_argument("--out", type=Path, help="output EPUB (default: Book.readalong.epub)")
    parser.add_argument("--language", default="en", help="publication language tag (default en)")
    args = parser.parse_args()
    output = args.out or args.index.with_name(args.index.name.removesuffix(".m4b.sync.json") + ".readalong.epub")
    try:
        export_readalong(args.index, output, args.language)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"Read-along EPUB: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
