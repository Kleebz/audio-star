from pathlib import Path
import sys
import json
import shutil
import subprocess

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from book_metadata import epub_cover
import audiobook


def test_epub2_cover_id_resolution():
    from ebooklib import epub
    book = epub.EpubBook()
    item = epub.EpubImage(uid="front", file_name="cover-art.png", media_type="image/png", content=b"test cover")
    book.add_item(item)
    book.add_metadata("OPF", "meta", None, {"name": "cover", "content": "front"})
    assert epub_cover(book) == (b"test cover", "cover-art.png")


def test_no_arbitrary_image_used_as_cover():
    from ebooklib import epub
    book = epub.EpubBook()
    book.add_item(epub.EpubImage(uid="illustration", file_name="figure1.png", media_type="image/png", content=b"not a cover"))
    assert epub_cover(book) is None


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_epub3_auto_cover_and_library_metadata_in_m4b_and_mp3(tmp_path, monkeypatch):
    from ebooklib import epub
    cover = tmp_path / "cover.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x96",
                    "-frames:v", "1", "-threads", "1", str(cover)], check=True)
    book = epub.EpubBook()
    book.set_identifier("cover-test")
    book.set_title("Cover test book")
    book.add_author("Example Author")
    book.set_language("en")
    book.set_cover("cover.png", cover.read_bytes())
    ch = epub.EpubHtml(title="Story", file_name="c.xhtml")
    ch.content = "<h1>Story</h1><p>Once upon a time.</p>"
    book.add_item(ch)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.toc = [ch]
    book.spine = [ch]
    source = tmp_path / "test.epub"
    epub.write_epub(str(source), book)
    out = tmp_path / "out"
    class FakeEngine:
        def synthesize(self, text):
            return (.2 * np.sin(np.arange(2400) * .1)).astype(np.float32)
    monkeypatch.setattr(audiobook, "engine_version", lambda engine: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda engine, device: "cpu")
    monkeypatch.setattr(audiobook, "load_engine", lambda *args, **kwargs: FakeEngine())
    base = ["audiobook.py", str(source), "--out", str(out), "--device", "cpu", "--keep-cache"]
    monkeypatch.setattr(sys, "argv", base + ["--readalong-epub"])
    assert audiobook.main() == 0
    def probe(path):
        return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
    result = probe(out / "test.m4b")
    assert result["format"]["tags"]["title"] == "Cover test book"
    assert result["format"]["tags"]["artist"] == "Example Author"
    assert result["format"]["tags"]["media_type"] == "2"
    assert any(stream["disposition"]["attached_pic"] for stream in result["streams"])
    from zipfile import ZipFile
    with ZipFile(out / "test.readalong.epub") as archive:
        assert "EPUB/cover.jpg" in archive.namelist()
        assert b'properties="cover-image"' in archive.read("EPUB/package.opf")
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **k: pytest.fail("do not load model during export"))
    monkeypatch.setattr(sys, "argv", base + ["--cached-only", "--format", "mp3", "--split"])
    assert audiobook.main() == 0
    track = next((out / "test").glob("*.mp3"))
    assert any(stream["disposition"]["attached_pic"] for stream in probe(track)["streams"])
