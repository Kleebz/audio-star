"""Version selection is opt-in, local and independent of the published library."""
import json
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import environments as env


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(env, "STATE", tmp_path / "private")
    names = []
    for name in ("original", "candidate"):
        path = tmp_path / (name + ".toml")
        path.write_text((env.ROOT / "profiles/adapter-example.toml").read_text()
                        .replace('".venv"', '"current"').replace('tone-v1', name))
        names.append(str(path))
    return names


def test_managed_resume_and_rollback(profiles, monkeypatch):
    saved, newer = profiles
    calls = []
    monkeypatch.setattr(env.subprocess, "call", lambda cmd, **kw: calls.append(cmd))
    env.promote(saved)
    env.managed("old", None, ["--batch", "dir"])
    env.promote(newer)
    Path(saved).unlink()
    env.managed("new", None, ["book.txt"])
    env.managed("old", None, [])
    assert calls[0] == calls[2]
    assert "--adapter-model=candidate" in calls[1]
    with pytest.raises(ValueError, match="already"):
        env.managed("old", newer, [])
    env.promote()
    assert env.production()["selector"] == saved
    with pytest.raises(ValueError):
        env.managed("../bad", None, ["a"])
    assert not (env.STATE / "jobs/old.json").stat().st_mode & 0o077


def test_desktop_parent_path_can_check_terminal_pin(monkeypatch):
    python = Path(sys.executable)
    pin = env.inventory(python)
    entry = python.parent / ".." / python.parent.name / python.name
    monkeypatch.setattr(sys, "executable", str(entry))
    assert env.inventory(python) == pin
    assert env.inventory(entry)["python"] == str(entry)


def test_runtime_guard(profiles):
    pin = env.snapshot(profiles[0])
    pin["runtime"]["version"] = "changed"
    with pytest.raises(ValueError, match="packages"):
        env.check(pin)
    pin = env.snapshot(profiles[0])
    pin["assets"].clear()
    with pytest.raises(ValueError, match="adapter"):
        env.check(pin)


def test_hub_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    hub = tmp_path / "models--Qwen--example"
    (hub / "refs").mkdir(parents=True)
    (hub / "refs/main").write_text("abc")
    assert env.revision("Qwen/example") is None
    (hub / "snapshots/abc").mkdir(parents=True)
    assert env.revision("Qwen/example") == "abc"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_managed_book_receipt_and_export_only_change(tmp_path, profiles):
    profile = Path(profiles[0])
    profile.write_text(profile.read_text().replace('adapter_model = "original"', 'adapter_model = "tone-v1"'))
    source = tmp_path / "story.txt"
    source.write_text("One short test.")
    out, cache = tmp_path / "out", tmp_path / "cache"
    args = [str(source), "--out", str(out), "--cache-dir", str(cache)]
    assert env.managed("first", str(profile), args) == 0
    receipt = next(cache.rglob("runtime.json"))
    info = env.read(receipt)
    assert info["synthesis"]["runtime"]["python"] == sys.executable
    chapter = next(cache.rglob("0001_*.wav"))
    before = chapter.stat().st_mtime_ns
    assert env.managed("other", str(profile), [*args, "--bitrate", "80"]) == 0
    assert env.read(receipt)["export"]["bitrate"] == 80
    assert chapter.stat().st_mtime_ns == before
    info["synthesis"]["compatibility"] = -1
    receipt.write_text(json.dumps(info))
    assert env.managed("first", None, []) != 0
    assert chapter.stat().st_mtime_ns == before


def test_actions_do_not_replace_original_job(profiles, monkeypatch):
    calls = []
    monkeypatch.setattr(env.subprocess, "call", lambda cmd, **kw: calls.append(cmd))
    env.managed("old", profiles[0], ["book.txt", "--preflight"])
    env.managed("old", None, ["--regen-chapter", "3"])
    env.managed("old", None, [])
    assert "--preflight" in calls[0] and "--preflight" not in calls[1]
    assert calls[1][-3:] == ["--regen-chapter", "3", "--offline"]
    assert "book.txt" in calls[2] and "--regen-chapter" not in calls[2]
    with pytest.raises(ValueError):
        env.managed("other", profiles[0], ["book.txt", "--qwen-reference", "x.wav"])


def test_audit_only_change_does_not_block_audio_reuse():
    from cli_options import render_parser
    flags = render_parser().parse_args(["--audit"])
    settings = {"engine": "adapter", "model": "tone"}
    automatic = env.receipt(settings, sys.executable, flags)
    flags.audit_language = "en"
    english = env.receipt(settings, sys.executable, flags)
    env.compatible(automatic, english)
    assert automatic["audit"] != english["audit"]
    assert automatic["synthesis"] == english["synthesis"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_real_candidate_render_rollback_and_old_chapter_preview(tmp_path, profiles):
    from validate_profile import fingerprint, one, SAMPLE

    original, candidate = profiles
    for name, rate in zip(profiles, (24000, 16000)):
        template = (env.ROOT / "profiles/adapter-example.toml").read_text()
        Path(name).write_text(template.replace('".venv"', '"current"').replace("24000", str(rate)))
    source = tmp_path / "book.txt"
    shutil.copyfile(SAMPLE, source)

    def edition(name):
        return [str(source), "--out", str(tmp_path / name), "--cache-dir", str(tmp_path / (name + "-cache"))]

    env.promote(original)
    assert env.managed("old", None, [*edition("old"), "--preflight"]) == 0
    env.promote(candidate)
    assert env.managed("audition", None, edition("new")) == 0
    new_book = one(tmp_path / "new", "*.m4b")
    untouched = fingerprint(new_book)
    assert env.managed("old", None, []) == 0
    old_book = one(tmp_path / "old", "*.m4b")
    before = fingerprint(old_book)
    assert env.read(one(tmp_path / "new-cache", "runtime.json"))["synthesis"]["sample_rate"] == 16000
    assert env.read(one(tmp_path / "old-cache", "runtime.json"))["synthesis"]["sample_rate"] == 24000
    assert env.managed("old", None, ["--regen-chapter", "2"]) == 0
    assert one(tmp_path / "old/previews", "*.wav").is_file()
    assert fingerprint(old_book) == before
    env.promote()
    assert env.production()["selector"] == original
    assert fingerprint(new_book) == untouched
    assert fingerprint(old_book) == before


def test_competing_job_creation_cannot_execute_unpinned_arguments(profiles, monkeypatch):
    real = env.check
    job = env.STATE / "jobs/concurrent.json"

    def competing(pin):
        env.save(job, {"args": ["other.txt"], "pin": pin})
        return real(pin)

    monkeypatch.setattr(env, "check", competing)
    monkeypatch.setattr(env.subprocess, "call", lambda *a, **kw: pytest.fail("ran conflicting command"))
    with pytest.raises(FileExistsError):
        env.managed("concurrent", profiles[0], ["mine.txt"])
    assert env.read(job)["args"] == ["other.txt"]


def test_light_check_snapshot_is_independent_of_whisper(profiles, monkeypatch):
    profile = Path(profiles[0])
    profile.write_text(profile.read_text().replace("audit = false", "audio_checks = true"))
    pin = env.snapshot(str(profile))
    assert pin["dependencies"]["audio_checks"]["scipy"]
    assert "audit" not in pin["dependencies"]
    assert env.check(pin)[1][-1] == "--audio-checks"
    assert env.whisper_flags(["--audio-checks", "--no-audit"]) == ["--audit"]
    assert "--audit" in env.whisper_flags(pin["flags"])
    assert "--audit" not in pin["flags"]


def test_unnamed_launch_follows_promotion_and_rollback(profiles, monkeypatch):
    calls = []
    monkeypatch.setattr(env.os, "execv", lambda python, command: calls.append(command))
    original, candidate = profiles
    env.promote(original)
    env.promote(candidate)
    Path(candidate).write_text(Path(original).read_text())
    args = ["a book.txt", "--preview", "12"]
    env.launch(args)
    assert "--adapter-model=candidate" in calls[-1]
    assert calls[-1][-3:] == args
    with pytest.raises(ValueError, match="changed since promotion"):
        env.launch(["--validate"])
    env.promote()
    env.launch(args)
    assert "--adapter-model=original" in calls[-1]
    assert not (env.STATE / "jobs").exists()
