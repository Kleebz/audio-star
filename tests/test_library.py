"""Library layout, read-only planning and legacy import without TTS models."""
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from ebooklib import epub

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audiobook
import preflight
from library_output import LibraryBook, check_destination, digest, read_metadata
from organize_book import organize
from render_output import staged_exports


def test_series_metadata_and_portable_names():
    book = epub.EpubBook()
    book.add_metadata("OPF", "meta", "Story Cycle", {"property": "belongs-to-collection", "id": "s"})
    for key, value in [("collection-type", "series"), ("group-position", "2.5")]:
        book.add_metadata("OPF", "meta", value, {"property": key, "refines": "#s"})
    info = read_metadata(book, "L’été: A / B", "A. Writer")
    assert info.folder == Path("library/L’été A B")
    assert info.author_folder == Path("library/A. Writer/Story Cycle/2.5 - L’été A B")
    assert read_metadata(book, "Title", None, "New", "1").author_folder == Path("library/Unknown Author/New/1 - Title")
    unsafe = LibraryBook("../../..", "C:\\..", "../x")
    assert not unsafe.folder.is_absolute() and ".." not in unsafe.folder.parts
    assert not unsafe.author_folder.is_absolute() and ".." not in unsafe.author_folder.parts
    assert len(LibraryBook("水" * 200, None).stem.encode()) <= 180


def test_protect_existing_book_and_unrelated_directories(tmp_path):
    folder = Path("library/A/Title")
    (tmp_path / folder).mkdir(parents=True)
    (tmp_path / folder / "file.m4b").write_bytes(b"keep")
    with pytest.raises(ValueError, match="Existing book"):
        check_destination(tmp_path, folder, "file.m4b.sync.json", "other", {"file.m4b"})
    (tmp_path / "library/link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe"):
        check_destination(tmp_path, Path("library/link/title"), "index", "test", set())
    with pytest.raises(ValueError, match="inside"):
        check_destination(tmp_path, folder / "Nested", "index", "test", set())


def test_explicit_title_overrides_existing_author_layout(tmp_path):
    book = LibraryBook("Story", "A Writer")
    index = "Story.m4b.sync.json"
    (tmp_path / book.author_folder).mkdir(parents=True)
    (tmp_path / book.author_folder / index).touch()
    assert book.output_folder(tmp_path, None, index) == book.author_folder
    assert book.output_folder(tmp_path, "title", index) == Path("library/Story")


def test_atomic_publication_and_failure(tmp_path):
    folder = Path("library/Writer/Title")
    with pytest.raises(ValueError):
        with staged_exports(tmp_path, folder) as root:
            (root / folder).mkdir(parents=True)
            (root / folder / "bad.m4b").touch()
            raise ValueError("validation failed")
    assert not (tmp_path / folder).exists()
    with staged_exports(tmp_path, folder) as root:
        (root / folder).mkdir(parents=True)
        (root / folder / "good.m4b").touch()
        assert not (tmp_path / folder).exists()
    assert (tmp_path / folder / "good.m4b").exists()


def test_exclusive_lock_and_release(tmp_path):
    with ExitStack() as first, ExitStack() as second:
        preflight.lock_paths(first, [tmp_path / "one", tmp_path / "two"])
        with pytest.raises(ValueError, match="Another render"):
            preflight.lock_paths(second, [tmp_path / "two"])
    with ExitStack() as retry:
        preflight.lock_paths(retry, [tmp_path / "two"])


def test_space_budgets_share_device(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: type("Volume", (), {"free": 100}))
    with pytest.raises(ValueError, match="Insufficient"):
        preflight.check_space([(tmp_path / "cache", 80), (tmp_path / "out", 30)])


def test_languages_and_suspicious_chapters(capsys):
    chapters = [("01_Copyright", "Die Frau und der Mann sind nicht allein. " * 20),
                ("02_Footnotes", "Notes.")]
    with pytest.raises(ValueError, match="language mismatch"):
        preflight.check_text(chapters, "en", "English", True)
    output = capsys.readouterr().out
    assert "German" in output and "1 (Copyright)" in output and "2 (Footnotes)" in output
    preflight.check_text(chapters, "de", "German", False)


def test_preflight_without_writing_or_loading_tts(tmp_path, monkeypatch, capsys):
    source = tmp_path / "book.txt"
    source.write_text("Chapter 1\n\nThe rain fell softly.")
    out = tmp_path / "out"
    monkeypatch.setattr(audiobook, "engine_version", lambda engine: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *args: "cuda")
    monkeypatch.setattr(audiobook, "load_engine", lambda *args, **kw: pytest.fail("unexpected synthesis"))
    monkeypatch.setattr(preflight, "free_vram", lambda: 1000)
    monkeypatch.setattr(preflight, "gpu_name", lambda: "NVIDIA GeForce GTX 1080 Ti")
    monkeypatch.setattr(sys, "argv", [
        "audiobook.py", str(source), "--engine", "qwen", "--library", "--preflight",
        "--qwen-decoder", "staged", "--qwen-dtype", "float32", "--format", "wav",
        "--split", "--out", str(out), "--author", "Writer", "--title", "Novel"])
    assert audiobook.main() == 0
    log = capsys.readouterr().out
    assert "library/Novel" in log and "GTX 1080 Ti" in log and "low free VRAM" in log
    assert "Disk at" in log and not out.exists()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_library_export_import_and_preview(tmp_path, monkeypatch):
    source = tmp_path / "old_source.epub"
    cover = tmp_path / "cover.png"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=60x90",
                    "-frames:v", "1", "-threads", "1", str(cover)], check=True)
    book = epub.EpubBook()
    book.set_identifier("urn:isbn:9781234567890")
    book.set_title("Rain & Snow")
    book.set_language("en")
    book.add_author("A Writer")
    book.set_cover("front.png", cover.read_bytes())
    book.add_metadata("DC", "publisher", "Test Press")
    book.add_metadata("DC", "subject", "Fiction")
    book.add_metadata("OPF", "meta", None, {"name": "calibre:series", "content": "Weather"})
    book.add_metadata("OPF", "meta", None, {"name": "calibre:series_index", "content": "3.0"})
    chapter = epub.EpubHtml(title="Storm", file_name="c.xhtml")
    chapter.content = "<h1>CHAPTER II.</h1><p>The rain stopped.</p>"
    book.add_item(chapter)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.toc = [chapter]
    book.spine = [chapter]
    epub.write_epub(str(source), book)

    class Engine:
        def synthesize(self, text):
            return (.2 * np.sin(np.arange(2400) * .1)).astype(np.float32)

    monkeypatch.setattr(audiobook, "engine_version", lambda _: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *args: "cpu")
    monkeypatch.setattr(audiobook, "load_engine", lambda *args, **kw: Engine())
    out = tmp_path / "out"
    def run(*options):
        monkeypatch.setattr(sys, "argv", ["audiobook.py", str(source), "--out", str(out),
                          "--cache-dir", str(tmp_path / "cache"), "--sync-text", "--keep-cache", *options])
        assert audiobook.main() == 0

    run("--library", "--preview", "20")
    report = json.loads(next((out / "reports").glob("*.import.json")).read_text())
    assert report["source"] == source.name and report["chapters"] == 1
    assert report["chapter_titles"] == ["Chapter 2 — Storm"]
    assert list((out / "previews").glob("*.m4b")) and not (out / "library").exists()
    run()
    old = out / "old_source.m4b"
    saved = digest(old)
    run("--library", "--cached-only")
    folder = out / "library/Rain & Snow"
    assert {p.name for p in folder.iterdir()} == {
        "Rain & Snow" + ext for ext in [".m4b", ".m4b.vtt", ".m4b.sync.json", ".epub"]
    } | {"cover.jpg", "metadata.opf"}
    assert digest(folder / "Rain & Snow.epub") == digest(source)
    (folder / "server-notes.txt").write_text("Preserve these")
    run("--library", "--cached-only", "--bitrate", "64")
    assert (folder / "server-notes.txt").read_text() == "Preserve these"
    with pytest.raises(SystemExit):
        run("--library", "--speed", "1.25")
    with pytest.raises(SystemExit):
        run("--library", "--no-sync-text")
    opf = ET.parse(folder / "metadata.opf")
    assert opf.findtext(".//{*}creator") == "A Writer"
    assert opf.find(".//{*}meta[@name='calibre:series']").get("content") == "Weather"
    assert opf.find(".//{*}meta[@name='calibre:series_index']").get("content") == "3"
    assert opf.findtext(".//{*}publisher") == "Test Press"
    assert opf.findtext(".//{*}subject") == "Fiction"
    assert "9781234567890" in [node.text for node in opf.findall(".//{*}identifier")]
    imported = organize(old, source, tmp_path / "import")
    assert imported == tmp_path / "import/library/Rain & Snow"
    assert organize(old, source, tmp_path / "grouped", layout="author") == (
        tmp_path / "grouped/library/A Writer/Weather/3 - Rain & Snow")
    assert digest(imported / "Rain & Snow.m4b") == saved == digest(old)
    index = json.loads((imported / "Rain & Snow.m4b.sync.json").read_text())
    assert index["chapters"][0]["title"] == "Chapter 2 — Storm"
    assert index["chapters"][0]["text"] == "CHAPTER II.\n\nThe rain stopped."
    assert index["segments"][0]["audio_href"] == "Rain & Snow.m4b"
    with pytest.raises(ValueError, match="Refusing to replace"):
        organize(old, source, tmp_path / "import")
    with pytest.raises(ValueError, match="Source checksum"):
        organize(old, cover, tmp_path / "import2")
    run("--library-layout", "author", "--cached-only", "--format", "mp3", "--split", "--out", str(tmp_path / "tracks"))
    assert len(list((tmp_path / "tracks/library/A Writer/Weather/3 - Rain & Snow").glob("*.mp3"))) == 1
