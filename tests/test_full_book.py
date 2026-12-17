"""Full-book output and cache-only export tests using real FFmpeg, no models."""
import json
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_STORED
from xml.etree import ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import audiobook


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                    reason="FFmpeg required for packaging integration test")
@pytest.mark.parametrize("heading,label", [
    ("Chapter 1", "Chapter 1"),
    ("CHAPTER I. L’été #1 & the Key", "Chapter 1 — L’été #1 & the Key"),
])
def test_full_book_m4b_and_split_reexport_without_synthesis(tmp_path, monkeypatch, heading, label):
    source = tmp_path / "test_book.txt"
    source.write_text(f"{heading}\n\nThe story begins.\n\nChapter 2\n\nThe story ends.")
    out = tmp_path / "output"
    cache = tmp_path / "working-cache"
    calls = []

    class FakeEngine:
        def synthesize(self, text):
            calls.append(text)
            return (.2 * np.sin(np.arange(2400) * .1)).astype(np.float32)

    monkeypatch.setattr(audiobook, "engine_version", lambda engine: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda engine, device: "cpu")
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **kw: FakeEngine())
    base = ["audiobook.py", str(source), "--out", str(out), "--cache-dir", str(cache), "--device", "cpu",
            "--title", "Book #1; test", "--author", "An Author", "--continuous-context", "--sync-text"]
    monkeypatch.setattr(sys, "argv", base + ["--keep-cache", "--bitrate", "128", "--readalong-epub"])
    assert audiobook.main() == 0
    assert len(calls) == 2
    assert calls[0].startswith(heading + ".")
    result = out / "test_book.m4b"
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_chapters",
                                               "-show_format", "-of", "json", str(result)]))
    assert [chapter["tags"]["title"] for chapter in probe["chapters"]] == [label, "Chapter 2"]
    assert probe["format"]["tags"]["title"] == "Book #1; test"
    assert probe["format"]["tags"]["artist"] == "An Author"
    assert list(cache.glob("_chapters_test_book/*/*.wav"))
    assert not list(out.glob("_chapters_*/"))
    index = json.loads((out / "test_book.m4b.sync.json").read_text())
    assert index["audio"][0]["href"] == "test_book.m4b"
    assert [section["title"] for section in index["chapters"]] == [label, "Chapter 2"]
    assert index["segments"][1]["start_ms"] == index["chapters"][1]["start_ms"]
    assert (out / "test_book.m4b.vtt").read_text().startswith("WEBVTT\n")
    with ZipFile(out / "test_book.readalong.epub") as archive:
        first = archive.infolist()[0]
        assert first.filename == "mimetype" and first.compress_type == ZIP_STORED
        assert archive.read("mimetype") == b"application/epub+zip"
        assert archive.testzip() is None
        ns = {"opf": "http://www.idpf.org/2007/opf", "smil": "http://www.w3.org/ns/SMIL", "x": "http://www.w3.org/1999/xhtml"}
        opf = ET.fromstring(archive.read("EPUB/package.opf"))
        nav = ET.fromstring(archive.read("EPUB/nav.xhtml"))
        assert [a.text for a in nav.findall(".//x:a", ns)] == [label, "Chapter 2"]
        first_chapter = ET.fromstring(archive.read("EPUB/c0001.xhtml"))
        assert [h.text for h in first_chapter.findall(".//x:h1", ns)] == [heading + "."]
        overlay_items = [item for item in opf.findall(".//opf:manifest/opf:item", ns) if item.get("media-overlay")]
        assert len(overlay_items) == 2
        for item in overlay_items:
            cid = item.get("id")
            smil = ET.fromstring(archive.read(f"EPUB/{cid}.smil"))
            xhtml = ET.fromstring(archive.read(f"EPUB/{cid}.xhtml"))
            for target in smil.findall(".//smil:text", ns):
                anchor = target.get("src").split("#")[1]
                assert xhtml.find(f".//*[@id='{anchor}']") is not None
        audio = tmp_path / "overlay.m4a"
        audio.write_bytes(archive.read("EPUB/audio/book.m4a"))
        def packet_hash(path):
            return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                                            "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-"])
        assert packet_hash(audio) == packet_hash(result)

    def no_model(*args, **kwargs):
        pytest.fail("A cached-only export must not synthesize or load a model")

    monkeypatch.setattr(audiobook, "load_engine", no_model)
    monkeypatch.setattr(sys, "argv", base + ["--cached-only", "--split", "--format", "mp3"])
    assert audiobook.main() == 0
    tracks = sorted((out / "test_book").glob("*.mp3"))
    assert len(tracks) == 2
    tags = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_format",
                                               "-of", "json", str(tracks[0])]))
    assert tags["format"]["tags"]["title"] == label
    assert len(calls) == 2
    assert result.is_file()
    assert list(cache.glob("_chapters_test_book/*/*.wav"))
    split_index = json.loads((out / "test_book.mp3.split.sync.json").read_text())
    assert len(split_index["audio"]) == 2
    assert split_index["segments"][1]["file_start_ms"] == 0
    assert split_index["segments"][1]["start_ms"] > 0
    assert all((out / item["webvtt_href"]).is_file() for item in split_index["audio"])


def test_cached_only_requires_existing_complete_chapters(tmp_path, monkeypatch):
    source = tmp_path / "test_book.txt"
    source.write_text("Chapter 1\n\nThe story begins.")
    monkeypatch.setattr(audiobook, "engine_version", lambda engine: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda engine, device: "cpu")
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **k: pytest.fail("must not load engine"))
    monkeypatch.setattr(sys, "argv", ["audiobook.py", str(source), "--out", str(tmp_path / "out"),
                                     "--cached-only", "--format", "wav", "--split"])
    with pytest.raises(SystemExit) as error:
        audiobook.main()
    assert error.value.code == 2


def test_export_rolls_back_previous_files_on_publish_error(tmp_path, monkeypatch):
    from render_output import staged_exports
    (tmp_path / "a.m4b").write_bytes(b"old")
    (tmp_path / "z.vtt").write_bytes(b"original")
    replace = Path.replace

    def interrupted(path, target):
        if path.name == "z.vtt":
            raise OSError("publish failed")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="publish failed"):
        with staged_exports(tmp_path) as stage:
            (stage / "a.m4b").write_bytes(b"new")
            (stage / "b.json").write_bytes(b"new")
            (stage / "z.vtt").write_bytes(b"new")
    assert (tmp_path / "a.m4b").read_bytes() == b"old"
    assert (tmp_path / "z.vtt").read_bytes() == b"original"
    assert not (tmp_path / "b.json").exists()
