"""Preview and commit a single chapter without loading model weights."""
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import audiobook
import qwen_staged as staged
from library_output import digest


@pytest.fixture
def story(tmp_path, monkeypatch):
    source = tmp_path / "story.txt"
    source.write_text("Chapter 1\n\nShe left the library.\n\nChapter 2\n\nJean found the key.\n\nChapter 3\n\nShe went home.")
    out, cache = tmp_path / "out", tmp_path / "cache"
    monkeypatch.setattr(audiobook, "engine_version", lambda _: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *a: "cuda")
    monkeypatch.setattr(audiobook, "qwen_precision", lambda *a: "float32")
    calls = []

    def tokens(engine, text):
        calls.append(text)
        return staged.SpeechTokens(np.full((4, 16), len(calls), dtype=int), 1)

    def decode(t):
        return (.2 * np.sin(np.arange(4800 + int(t.codes[0, 0]) * 2400) * .1)).astype(np.float32)

    monkeypatch.setattr(staged, "generate_tokens", tokens)
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **kw: object())
    monkeypatch.setattr(audiobook, "QwenGpuDecoder", lambda *a: SimpleNamespace(decode=decode))
    base = ["audiobook.py", str(source), "--engine", "qwen", "--qwen-decoder", "staged",
            "--qwen-dtype", "float32", "--sync-text", "--compact-cache", "--library",
            "--continuous-context", "--out", str(out), "--cache-dir", str(cache)]

    def run(*args):
        monkeypatch.setattr(sys, "argv", base + list(args))
        return audiobook.main()

    return SimpleNamespace(run=run, out=out, cache=cache, source=source, calls=calls,
                           split=("--split", "--format", "wav"))


def test_accept_reuses_precise_take_and_resumes_after_compaction(story, tmp_path):
    run = lambda *args: story.run(*story.split, *args)
    assert run() == 0
    assert len(story.calls) == 3
    index = next(story.out.rglob("*.sync.json"))
    old = json.loads(index.read_text())
    tracks = [index.parent / item["href"] for item in old["audio"]]
    original = [digest(p) for p in tracks]
    assert not list(story.cache.rglob("*.wav"))
    assert run("--regen-chapter", "2", "--preflight") == 0
    assert not list(story.cache.rglob("retakes"))
    rules = tmp_path / "say.json"
    rules.write_text(json.dumps({"Jean": "Jeen"}))
    assert run("--regen-chapter", "2", "--chapter-pronunciations", str(rules)) == 0
    assert len(story.calls) == 4 and "Jeen" in story.calls[-1]
    assert [digest(p) for p in tracks] == original
    assert json.loads(index.read_text()) == old
    preview = next((story.out / "previews").glob("*.wav"))
    expected = [original[0], digest(preview), original[2]]
    assert original != expected
    rules.unlink()
    assert run("--accept-chapter", "2") == 0
    assert [digest(p) for p in tracks] == expected
    new = json.loads(index.read_text())
    assert set(new["source"]["chapter_takes"]) == {"2"}
    assert new["chapters"][2]["start_ms"] > old["chapters"][2]["start_ms"]
    assert "Jean" in new["segments"][1]["text"]
    assert "Jeen" in new["segments"][1]["spoken_text"]
    assert len(story.calls) == 4
    with pytest.raises(SystemExit):
        run("--accept-chapter", "2")
    assert run("--keep-cache") == 0
    assert [digest(p) for p in tracks] == expected
    assert json.loads(index.read_text()) == new
    assert len(story.calls) == 4


def test_reroll_and_reject_missing_or_changed_audio(story):
    run = lambda *args: story.run(*story.split, *args)
    with pytest.raises(SystemExit):
        run("--regen-chapter", "1")
    assert run() == 0
    index = next(story.out.rglob("*.sync.json"))
    original = digest(index)
    for opts in [("--accept-chapter", "1"), ("--regen-chapter", "0"),
                 ("--regen-chapter", "4"), ("--regen-chapter", "1", "--cached-only"),
                 ("--regen-chapter", "2", "--chapter", "2"), ("--regen-chapter", "2", "--preview"),
                 ("--regen-chapter", "1", "--accept-chapter", "1")]:
        with pytest.raises(SystemExit):
            run(*opts)
    assert run("--regen-chapter", "1") == 0
    preview = next((story.out / "previews").glob("*.wav"))
    first = digest(preview)
    first_wave = next(story.cache.rglob("retakes/*/0001*.wav"))
    assert run("--regen-chapter", "1") == 0
    assert digest(preview) != first
    assert not first_wave.exists()
    assert list(first_wave.parent.rglob("*.npz"))
    assert len(story.calls) == 5
    second = preview.read_bytes()
    preview.write_bytes(b"bad")
    with pytest.raises(SystemExit):
        run("--accept-chapter", "1")
    preview.write_bytes(second)
    next(story.cache.rglob("segments_0003/*.npz")).unlink()
    with pytest.raises(SystemExit):
        run("--accept-chapter", "1")
    assert len(story.calls) == 5 and digest(index) == original


def test_publication_error_restores_previous_book_and_active_take(story, monkeypatch):
    run = lambda *args: story.run(*story.split, *args)
    assert run() == 0
    assert run("--regen-chapter", "1") == 0
    assert run("--accept-chapter", "1") == 0
    assert run("--regen-chapter", "2") == 0
    registry = next(story.cache.rglob("active.json"))
    index = next(story.out.rglob("*.sync.json"))
    original = {p: digest(p) for p in [*index.parent.iterdir(), registry]}
    real_replace = Path.replace
    def fail_once(src, dest):
        if dest == index and "new" in src.parts:
            raise OSError("simulated failure")
        return real_replace(src, dest)
    with monkeypatch.context() as m:
        m.setattr(Path, "replace", fail_once)
        assert run("--accept-chapter", "2") == 1
    assert all(digest(path) == h for path, h in original.items())
    assert run("--accept-chapter", "2") == 0
    assert set(json.loads(registry.read_text())) == {"1", "2"}
    assert len(story.calls) == 5


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_combined_book_rebuild_updates_markers_cues_and_readalong(story):
    assert story.run("--readalong-epub") == 0
    index = next(story.out.rglob("*.sync.json"))
    export_key = json.loads(index.read_text())["source"]["export_key"]
    vtt = next(story.out.rglob("*.vtt"))
    readalong = next(story.out.rglob("*.readalong.epub"))
    audio = next(story.out.rglob("*.m4b"))
    old = {p: digest(p) for p in (index, vtt, readalong, audio)}
    assert story.run("--regen-chapter", "2") == 0
    assert all(digest(p) == previous for p, previous in old.items())
    assert story.run("--accept-chapter", "2") == 0
    assert all(digest(p) != previous for p, previous in old.items())
    assert json.loads(index.read_text())["source"]["export_key"] == export_key
    assert len(story.calls) == 4


def test_interrupted_preview_resumes_same_take_and_checks_rules(story, monkeypatch):
    run = lambda *args: story.run(*story.split, "--no-library", *args)
    assert run() == 0
    with monkeypatch.context() as m:
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt
        m.setattr(audiobook, "validate_audio", interrupt)
        assert run("--regen-chapter", "2") == 130
    receipt = next(story.cache.rglob("chapter-2.json"))
    original = json.loads(receipt.read_text())
    assert "ready" not in original
    with pytest.raises(SystemExit):
        run("--accept-chapter", "2")
    assert run("--regen-chapter", "2") == 0
    completed = json.loads(receipt.read_text())
    assert completed["take"] == original["take"]
    assert len(story.calls) == 4
    completed["take"]["rules"] = {"Unused": "Different"}
    receipt.write_text(json.dumps(completed))
    with pytest.raises(SystemExit):
        run("--accept-chapter", "2")
    completed["take"]["rules"] = {}
    receipt.write_text(json.dumps(completed))
    assert run("--accept-chapter", "2") == 0
    assert len(story.calls) == 4


def test_legacy_book_needs_matching_retained_waves(story):
    run = lambda *args: story.run(*story.split, "--keep-cache", *args)
    assert run() == 0
    index = next(story.out.rglob("*.sync.json"))
    old = json.loads(index.read_text())
    key = old["source"].pop("render_key")
    old["chapters"][2]["end_ms"] += 50
    index.write_text(json.dumps(old))
    with pytest.raises(SystemExit):
        run("--regen-chapter", "1")
    old["chapters"][2]["end_ms"] -= 50
    index.write_text(json.dumps(old))
    assert run("--regen-chapter", "1") == 0
    assert run("--accept-chapter", "1") == 0
    assert json.loads(index.read_text())["source"]["render_key"] == key
    assert len(story.calls) == 4


def test_refuse_incomplete_cache_and_changed_edition(story):
    run = lambda *args: story.run(*story.split, *args)
    assert run() == 0
    assert run("--regen-chapter", "1") == 0
    index = next(story.out.rglob("*.sync.json"))
    original = index.read_bytes()
    index.write_bytes(original + b"\n")
    with pytest.raises(SystemExit):
        run("--accept-chapter", "1")
    index.write_bytes(original)
    next(story.cache.rglob("segments_0003/*.npz")).unlink()
    with pytest.raises(SystemExit):
        run("--regen-chapter", "1")
    assert len(story.calls) == 4
