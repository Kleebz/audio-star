"""Exercise directory queues with temporary books and a model-free adapter."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ebooklib import epub
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import batch_render
from cli_options import render_parser


def test_discovery_is_shallow_and_skips_reference_text(tmp_path):
    for name in ["z.txt", "A book.EPUB", ".tmp.epub", "b.readalong.epub", "voice.txt", "cover.jpg"]:
        (tmp_path / name).touch()
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested/other.txt").touch()
    parser = render_parser()
    args = parser.parse_args(["--batch", str(tmp_path), "--qwen-reference", str(tmp_path / "voice.wav")])
    assert [p.name for p in batch_render.inputs(args, parser)] == ["A book.EPUB", "z.txt"]


@pytest.mark.parametrize("flags", [[], ["book.epub"], ["--preview"], ["--title", "One"],
                                   ["--regen-chapter", "1"], ["--cooldown", "-1"], ["--no-sync-text"]])
def test_bad_queue_does_not_start(tmp_path, flags):
    parser = render_parser()
    if flags:
        (tmp_path / "first.txt").touch()
    args = parser.parse_args(["--batch", str(tmp_path), *flags])
    with pytest.raises(SystemExit):
        batch_render.inputs(args, parser)


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required for encoding tests")
    books, out, cache = (tmp_path / name for name in ("Books to read", "out", "cache"))
    books.mkdir()
    adapter = tmp_path / "tone.py"
    adapter.write_text("""from adapters.example import Tone
from pathlib import Path
import os
class TracedTone(Tone):
    def synthesize(self, text):
        with Path(__file__).with_name("calls").open("a") as log:
            print(os.getpid(), text, file=log)
        if 'interrupt' in text and not Path(__file__).with_name('resume').exists():
            raise KeyboardInterrupt
        if 'fail' in text:
            raise ValueError('synthetic failure')
        return super().synthesize(text)
def create(config):
    return TracedTone(config)
""")
    profile = tmp_path / "test.toml"
    profile.write_text('engine = "adapter"\nenvironment = "current"\n[options]\n'
                       f'adapter = {json.dumps(str(adapter))}\nadapter_model = "tone-v1"\n'
                       'device = "cpu"\nadapter_rate = 24000\n')
    def run(*flags, code=0):
        cmd = ["bash", str(ROOT / "render_book.sh"), "--batch", str(books), "--profile", str(profile),
               "--out", str(out), "--cache-dir", str(cache), *flags]
        result = subprocess.run(cmd, text=True, capture_output=True, cwd=tmp_path, timeout=90)
        assert result.returncode == code, result.stdout + result.stderr
        return result.stdout + result.stderr
    return books, out, cache, run


def test_batch_preflight_interrupt_resume_and_skip(batch, tmp_path):
    books, out, cache, run = batch
    a = books / "A story.txt"
    a.write_text("First story.")
    b = books / "B's story.TXT"
    b.write_text("Chapter 1\nKeep this line.\nChapter 2\nPlease interrupt here.")
    (books / "C.txt").write_text("Third story.")
    calls = tmp_path / "calls"
    log = run("--preflight")
    assert "3 pending" in log and not any(p.exists() for p in (out, cache, calls))
    log = run("--continue-on-error", code=130)
    assert "interrupted: B's story.TXT" in log and "ready: C.txt" in log
    assert "Third story." not in calls.read_text()
    first = next(out.rglob("*.m4b"))
    timestamp = first.stat().st_mtime_ns
    (tmp_path / "resume").touch()
    log = run()
    assert "skipped: A story.txt" in log and "completed: C.txt" in log
    assert calls.read_text().count("Keep this line.") == 1
    assert first.stat().st_mtime_ns == timestamp and len(list(out.rglob("*.m4b"))) == 3
    assert len({line.split()[0] for line in calls.read_text().splitlines() if line}) == 4
    assert [p.name for p in sorted(books.iterdir())] == [a.name, b.name, "C.txt"]
    report = json.loads(sorted((out / "reports").glob("batch-*.json"))[-1].read_text())
    assert [r["status"] for r in report["books"]] == ["skipped", "completed", "completed"]
    assert "Cannot verify" in run("--preflight", "--bitrate", "80", code=1)
    first.write_bytes(b"corrupt")
    assert "Cannot verify" in run("--preflight", code=1)
    assert first.read_bytes() == b"corrupt"


def write_epub(path, author):
    book = epub.EpubBook()
    book.set_identifier(path.stem)
    book.add_author(author)
    book.set_title("Storm")
    book.set_language("en")
    page = epub.EpubHtml(title="Rain", file_name="page.xhtml")
    page.content = "<h2>Rain</h2><p>It poured hard.</p>"
    book.add_item(page)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = book.toc = [page]
    epub.write_epub(str(path), book)


def test_errors_and_epub(batch, tmp_path):
    books, out, cache, run = batch
    bad = books / "A.txt"
    bad.write_text("")
    (books / "B.txt").write_text("Please fail this book.")
    write_epub(books / "C.epub", "A Writer")
    calls = tmp_path / "calls"
    assert "failed: A.txt" in run("--fail-fast", code=1)
    assert not calls.exists()
    log = run(code=1)
    assert "failed: A.txt" in log and "failed: B.txt" in log and "completed: C.epub" in log
    assert "synthetic failure" in log.split("Batch summary")[-1]
    assert next(out.rglob("*.m4b")) == out / "library/Storm/Storm.m4b"
    assert next(out.rglob("Storm.epub")).read_bytes() == (books / "C.epub").read_bytes()


def test_duplicate_destination_fails_before_synthesis(batch, tmp_path):
    books, out, cache, run = batch
    (books / "Big Book.txt").write_text("One.")
    (books / "Big_Book.txt").write_text("Two.")
    assert "Same output" in run(code=2)
    assert not (tmp_path / "calls").exists()


def test_batch_preserves_other_titles_and_refuses_existing_edition(batch, tmp_path):
    books, out, cache, run = batch
    author = out / "library" / "An Author"
    old = author / "Existing" / "Existing.m4b"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"earlier edition")
    for name in ("Existing", "First", "Second", "Third"):
        (books / f"{name}.txt").write_text(f"A tale called {name}.")
    log = run("--library-layout", "author", "--author", "An Author", code=1)
    assert "failed: Existing.txt" in log
    assert old.read_bytes() == b"earlier edition"
    assert "Existing" not in (tmp_path / "calls").read_text()
    assert sorted(p.stem for p in author.glob("*/*.m4b")) == ["Existing", "First", "Second", "Third"]


def test_same_title_can_use_author_layout_and_resume_without_moving_books(batch, tmp_path):
    books, out, cache, run = batch
    for name in ("One", "Two"):
        write_epub(books / f"{name}.epub", name)
    assert "--library-layout author" in run(code=2)
    assert not (tmp_path / "calls").exists()
    run("--library-layout", "author")
    for name in ("One", "Two"):
        assert (out / "library" / name / "Storm/Storm.m4b").is_file()
    (books / "New.txt").write_text("New book.")
    log = run()
    assert "skipped: One.epub" in log and "skipped: Two.epub" in log
    assert (out / "library/New/New.m4b").is_file()
    assert not (out / "library/Storm").exists()
    # A title-only export by one author can coexist with an older nested one.
    (out / "library/One/Storm").rename(out / "library/Storm")
    log = run("--preflight")
    assert "skipped: One.epub" in log and "skipped: Two.epub" in log


def test_flat_batch_protects_existing_companions_without_index(batch, tmp_path):
    books, out, cache, run = batch
    out.mkdir()
    (books / "Story.txt").write_text("A short story.")
    vtt = out / "Story.m4b.vtt"
    vtt.write_text("existing captions")
    assert "failed: Story.txt" in run("--no-library", "--preflight", code=1)
    assert vtt.read_text() == "existing captions"
    assert not (tmp_path / "calls").exists()


def test_stop_after_repeated_errors(tmp_path, monkeypatch):
    args = render_parser().parse_args(["--batch", str(tmp_path)])
    books = [tmp_path / name for name in ("A", "B", "C", "D")]
    rendered = []
    def run_one(source, result_file, *, planning):
        if planning:
            return dict(status="ready", index=str(source), minutes=None, words=1, space=[])
        rendered.append(source)
        return dict(status="failed")
    monkeypatch.setattr(batch_render, "run_one", run_one)
    assert batch_render.queue(args, books, tmp_path, tmp_path) == 1
    assert rendered == books[:3]


def test_acoustic_only_and_retrospective_audit(batch, tmp_path, monkeypatch):
    import audit_book
    books, out, cache, run = batch
    source = books / "Story.txt"
    shutil.copyfile(ROOT / "samples/book_pipeline_smoke.txt", source)
    # A sentinel guards against accidentally loading the optional model.
    fake = tmp_path / "faster_whisper.py"
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    info = tmp_path / "faster_whisper-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: faster-whisper\nVersion: 0.1\n")
    fake.write_text('raise AssertionError("No Whisper expected")')
    log = run("--audio-checks")
    assert "Audio checks" in log and "Transcripts" not in log
    report = json.loads(next(out.rglob("*.checks.json")).read_text())
    assert report["transcribed"] == 0 and not list(cache.rglob("audit-cache"))
    assert not list(out.rglob("*.audit.json"))
    assert json.loads(next(cache.rglob("runtime.json")).read_text())["audit"]["mode"] == "audio-checks"
    assert "skipped: Story.txt" in run("--audio-checks")
    book = next(out.rglob("*.m4b"))
    index = book.with_name(book.name + ".sync.json")
    saved = {p: p.read_bytes() for p in book.parent.iterdir() if p.is_file()}
    source.unlink()
    shutil.rmtree(cache)
    # Exercise the real FFmpeg, audit subprocess and transcript cache on test tones.
    mock_root = tmp_path / "diagnostic"
    mock_root.mkdir()
    shutil.copyfile(ROOT / "audit_audio.py", mock_root / "audit_audio.py")
    monkeypatch.setattr(audit_book, "ROOT", mock_root)
    fake.write_text("""from types import SimpleNamespace
class WhisperModel:
    def __init__(self, *args, **kw):
        assert kw['local_files_only'] and kw['device']=='cpu'
    def transcribe(self, audio, **kw):
        assert len(audio)>0
        return [SimpleNamespace(text='Test tone')], None
""")
    assert audit_book.main([str(book), "--device", "cpu", "--chapter", "2"]) == 0
    checked = json.loads(next(mock_root.rglob("*.audit.json")).read_text())
    assert checked["transcribed"] and all(s["chapter_number"] == 2 for s in checked["segments"])
    assert audit_book.main([str(book), "--device", "cpu"]) == 0
    assert not list(mock_root.rglob("*.wav"))
    assert all(p.read_bytes() == data for p, data in saved.items())
    assert not cache.exists()
    with pytest.raises(ValueError, match="chapter"):
        audit_book.book_entries(book, 0)
    obj = json.loads(index.read_text())
    obj["segments"][0]["spoken_text"] = "spoken pronunciation"
    index.write_text(json.dumps(obj))
    assert audit_book.book_entries(book)[0]["expected"] == "spoken pronunciation"
    obj["segments"][0]["file_start_ms"] = -1
    index.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="cue"):
        audit_book.book_entries(book)
    index.write_bytes(saved[index])
    book.write_bytes(bytes(book.stat().st_size))
    with pytest.raises(ValueError, match="checksum"):
        audit_book.book_entries(book)


def test_previous_whisper_batch_is_still_skipped(batch, tmp_path, monkeypatch):
    books, out, cache, run = batch
    (books / "A.txt").write_text("A little story.")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    info = tmp_path / "faster_whisper-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: faster-whisper\nVersion: 0.1\n")
    (tmp_path / "faster_whisper.py").write_text("""from types import SimpleNamespace
class WhisperModel:
    def __init__(self, *args, **kw): assert kw['local_files_only']
    def transcribe(self, audio, **kw): return [SimpleNamespace(text='A little story.')], None
""")
    run("--audit", "--audit-device", "cpu", "--audit-python", sys.executable)
    old = next(out.rglob("*.audit.json"))
    before = old.stat().st_mtime_ns
    assert "skipped: A.txt" in run("--audio-checks")
    assert old.stat().st_mtime_ns == before and not list(out.rglob("*.checks.json"))
    run("--audio-checks", "--bitrate", "80", code=1)
