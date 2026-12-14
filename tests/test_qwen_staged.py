"""Model-free checkpoint, migration and separate-stage lifecycle checks."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import audiobook
import qwen_staged as staged
from narration import Chunk, atomic_wav, cache_key, valid_wav


RATE = 24000
AUDIO = (.2 * np.sin(np.arange(2400) * .1)).astype(np.float32)


def tokens(value=1):
    return staged.SpeechTokens(np.full((4, 16), value, dtype=np.int64), 1)


def job(root, i, texts):
    return staged.ChapterJob(root / f"{i:04d}_chapter.wav", root / f"segments_{i:04d}",
                             [Chunk(text, .1) for text in texts])


def save_wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_wav(path, AUDIO, RATE)


def test_capture_upstream_boundary_and_remove_reference(monkeypatch):
    expected = tokens().codes
    class Tensor:
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return expected
    def original_decode(_):
        pytest.fail("talker stage must not decode")
    tokenizer = SimpleNamespace(decode=original_decode)
    engine = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(speech_tokenizer=tokenizer)),
                             reference_prompt=[SimpleNamespace(ref_code=np.zeros((1, 16)))],
                             synthesize=lambda text: tokenizer.decode([{"audio_codes": Tensor()}]))
    result = staged.generate_tokens(engine, "Narrate this.")
    np.testing.assert_array_equal(result.codes, expected)
    assert result.reference_steps == 1
    assert tokenizer.decode is original_decode  # restored on an interrupted call
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_numpy=lambda x: x))
    wav = np.arange(16, dtype=np.float32)
    def decode(items):
        np.testing.assert_array_equal(items[0]["audio_codes"], expected)
        return [wav], RATE
    np.testing.assert_array_equal(staged.decode_tokens(SimpleNamespace(decode=decode), result, 1), wav[4:])


def test_atomic_token_checkpoint_and_validation(tmp_path):
    path = tmp_path / "segment.npz"
    staged.save_tokens(path, tokens())
    restored = staged.read_tokens(path)
    np.testing.assert_array_equal(restored.codes, tokens().codes)
    assert restored.reference_steps == 1
    assert not path.with_suffix(".partial.npz").exists()
    path.write_bytes(b"truncated")
    assert staged.read_tokens(path) is None
    np.savez(path, codes=np.ones((3, 16), dtype=int), reference_steps=3)
    assert staged.read_tokens(path) is None
    with pytest.raises(ValueError):
        staged.SpeechTokens(np.ones((3, 15), dtype=int), 0).validate()


def test_resume_independently_in_both_stages(tmp_path, monkeypatch):
    jobs = [job(tmp_path, 1, ["Already complete"]),
            job(tmp_path, 2, ["Already decoded", "First missing", "Second missing"])]
    save_wav(jobs[0].target)
    first, second, third = [wav for wav, _ in jobs[1].waves()]
    save_wav(first)
    existing = first.read_bytes()
    events = []
    monkeypatch.setattr(staged, "release_cuda", lambda: events.append("release"))
    def talker_factory():
        events.append("talker")
        return object()
    def interrupted_generation(engine, text):
        events.append(text)
        if text == "Second missing":
            raise KeyboardInterrupt
        return tokens()
    monkeypatch.setattr(staged, "generate_tokens", interrupted_generation)
    with pytest.raises(KeyboardInterrupt):
        staged.prepare_audio(jobs, RATE, talker_factory, lambda: pytest.fail("must not decode"))
    assert staged.read_tokens(second.with_suffix(".npz")) is not None
    assert staged.read_tokens(third.with_suffix(".npz")) is None
    assert events == ["talker", "First missing", "Second missing", "release"]

    events.clear()
    def finish_generation(engine, text):
        events.append(text)
        return tokens(2)
    def interrupt_decoder():
        events.append("decoder")
        def decode(saved):
            if saved.codes[0, 0] == 2:
                raise KeyboardInterrupt
            return AUDIO
        return SimpleNamespace(decode=decode)
    monkeypatch.setattr(staged, "generate_tokens", finish_generation)
    with pytest.raises(KeyboardInterrupt):
        staged.prepare_audio(jobs, RATE, talker_factory, interrupt_decoder)
    assert events == ["talker", "Second missing", "release", "decoder", "release"]
    assert valid_wav(second, RATE) and not valid_wav(third, RATE)

    events.clear()
    staged.prepare_audio(jobs, RATE, lambda: pytest.fail("all needed tokens cached"),
                         lambda: SimpleNamespace(decode=lambda saved: AUDIO))
    assert valid_wav(third, RATE)
    assert first.read_bytes() == existing
    staged.prepare_audio(jobs, RATE, lambda: pytest.fail("already complete"),
                         lambda: pytest.fail("already decoded"))


def test_exact_legacy_migration_preserves_audio(tmp_path):
    settings = {"cache_version": 3, "engine": "qwen", "decoder": "staged", "voice": "narrator"}
    legacy = {**settings, "decoder": "cpu"}
    root = tmp_path / cache_key(settings)
    old = tmp_path / cache_key(legacy)
    old.mkdir()
    (old / "settings.json").write_text(json.dumps(legacy))
    jobs = [job(root, 1, ["Complete chapter"]), job(root, 2, ["One", "Two"])]
    save_wav(old / jobs[0].target.relative_to(root))
    wav, _ = jobs[1].waves()[0]
    source = old / wav.relative_to(root)
    save_wav(source)
    other, _ = jobs[1].waves()[1]
    save_wav((old / other.relative_to(root)).with_suffix(".partial.wav"))
    source_bytes = source.read_bytes()
    assert staged.legacy_cpu_cache(root, settings) == old
    status = staged.cache_status(jobs, root, RATE, old)
    assert status == {"chapters": 2, "completed_chapters": 1, "audio_segments": 2,
                      "token_only_segments": 0, "missing_segments": 1, "reusable_wavs": 2}
    assert not root.exists()  # read-only status
    assert staged.reuse_cpu_audio(jobs, root, old, RATE) == 2
    assert valid_wav(wav, RATE) and not other.exists()
    assert staged.reuse_cpu_audio(jobs, root, old, RATE) == 0
    atomic_wav(wav, AUDIO * .5, RATE)
    assert source.read_bytes() == source_bytes
    with pytest.raises(ValueError, match="No matching CPU-decoder cache"):
        staged.legacy_cpu_cache(root, {**settings, "voice": "different"})
    (old / "settings.json").write_text(json.dumps({**legacy, "voice": "wrong"}))
    with pytest.raises(ValueError, match="settings do not match"):
        staged.legacy_cpu_cache(root, settings)


def test_cli_resume_cpu_render_with_staged_cache(tmp_path, monkeypatch, capsys):
    source = tmp_path / "book.txt"
    source.write_text("Chapter 1\n\nThe story starts.\n\nChapter 2\n\nThe story ends.")
    out = tmp_path / "out"
    cache = tmp_path / "cache"
    monkeypatch.setattr(audiobook, "engine_version", lambda _: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *a: "cuda")
    monkeypatch.setattr(audiobook, "qwen_precision", lambda *a: "float32")
    monkeypatch.setattr(staged, "release_cuda", lambda: None)
    calls = []
    class InterruptedEngine:
        def synthesize(self, text):
            if calls:
                raise KeyboardInterrupt
            calls.append(text)
            return AUDIO
    monkeypatch.setattr(audiobook, "load_engine", lambda *a: InterruptedEngine())
    base = ["audiobook.py", str(source), "--engine", "qwen", "--out", str(out),
            "--cache-dir", str(cache), "--device", "cuda", "--qwen-dtype", "float32",
            "--format", "wav", "--split", "--continuous-context", "--keep-cache", "--sync-text"]
    monkeypatch.setattr(sys, "argv", base + ["--qwen-decoder", "cpu"])
    assert audiobook.main() == 130
    old = next(cache.glob("_chapters_book/*"))
    old_chapter = next(old.glob("0001*.wav"))
    before = old_chapter.read_bytes()
    new_args = base + ["--qwen-decoder", "staged", "--reuse-cpu-cache"]
    monkeypatch.setattr(sys, "argv", new_args + ["--cache-status"])
    assert audiobook.main() == 0
    assert "1/2 complete chapters; 1 segments already audio, 0 token-only, 1 need synthesis" in capsys.readouterr().out
    assert list(cache.glob("_chapters_book/*")) == [old]

    def generate(engine, text):
        calls.append(text)
        return tokens()
    monkeypatch.setattr(staged, "generate_tokens", generate)
    monkeypatch.setattr(audiobook, "QwenGpuDecoder", lambda *a: SimpleNamespace(decode=lambda saved: AUDIO))
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **kw: object())
    monkeypatch.setattr(sys, "argv", new_args)
    assert audiobook.main() == 0
    assert len(calls) == 2 and "ends" in calls[-1]
    assert old_chapter.read_bytes() == before
    assert len(list(out.glob("book/*.wav"))) == 2
    monkeypatch.setattr(audiobook, "load_engine", lambda *a: pytest.fail("cache-only export must not load a talker"))
    monkeypatch.setattr(audiobook, "QwenGpuDecoder", lambda *a: pytest.fail("cache-only export must not load a decoder"))
    monkeypatch.setattr(sys, "argv", base + ["--qwen-decoder", "staged", "--cached-only"])
    assert audiobook.main() == 0


@pytest.mark.parametrize("stage", ["tokens", "decode"])
@pytest.mark.parametrize("persistent", [True, False])
def test_cuda_oom_retries_only_failed_segment_and_resumes(tmp_path, monkeypatch, capsys, stage, persistent):
    jobs = [job(tmp_path, 1, ["Legacy"]), job(tmp_path, 2, ["First", "Second"])]
    save_wav(jobs[0].target)
    first, second = [p for p, _ in jobs[1].waves()]
    staged.save_tokens(first.with_suffix(".npz"), tokens(1))
    calls = []
    monkeypatch.setattr(staged, "release_cuda", lambda: None)

    def attempt(which):
        calls.append(which)
        if which == stage and (persistent or calls.count(which) == 1):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 MiB")

    def generate(model, text):
        assert text == "Second"
        attempt("tokens")
        return tokens(2)

    def decode(data):
        if data.codes[0, 0] == 2:
            attempt("decode")
        return AUDIO

    monkeypatch.setattr(staged, "generate_tokens", generate)
    def run():
        staged.prepare_audio(jobs, RATE, object, lambda: SimpleNamespace(decode=decode))

    if persistent:
        with pytest.raises(RuntimeError, match="chapter 2, segment 2.*after one retry"):
            run()
        assert not second.exists()
        assert staged.read_tokens(first.with_suffix(".npz")) is not None
        assert calls.count(stage) == 2
        persistent = False
        run()
        assert calls.count(stage) == 3
    else:
        run()
        assert calls.count(stage) == 2
    if stage == "decode":
        assert calls.count("tokens") == 1
    assert valid_wav(second, RATE)
    log = capsys.readouterr().out
    assert "2/3 complete, 1 remaining" in log
    assert "3/3 segments" in log
    assert log.count("retrying once") == 1


def test_ordinary_error_does_not_reload(tmp_path, monkeypatch):
    calls = []
    def fail():
        calls.append(1)
        raise RuntimeError("corrupt model")
    with pytest.raises(RuntimeError, match="corrupt model"):
        staged.prepare_audio([job(tmp_path, 1, ["A"])], RATE, fail, object)
    assert calls == [1]


def test_compaction_preserves_mixed_and_corrupt_chapters(tmp_path):
    jobs = [job(tmp_path, n, ["A", "B"]) for n in (1, 2, 3)]
    for item in jobs:
        save_wav(item.target)
        for wav, _ in item.waves():
            save_wav(wav)
            staged.save_tokens(wav.with_suffix(".npz"), tokens())
    jobs[1].waves()[1][0].with_suffix(".npz").unlink()
    jobs[2].waves()[0][0].with_suffix(".npz").write_bytes(b"corrupt")
    staged.compact_cache(jobs, RATE)
    assert not jobs[0].target.exists()
    assert all(not wav.exists() and staged.read_tokens(wav.with_suffix(".npz")) is not None
               for wav, _ in jobs[0].waves())
    for item in jobs[1:]:
        assert item.target.exists() and all(wav.exists() for wav, _ in item.waves())
    assert staged.compact_cache(jobs, RATE) == 0
    staged.prepare_audio(jobs, RATE, lambda: pytest.fail("no generation"),
                         lambda: SimpleNamespace(decode=lambda t: AUDIO))
    assert all(valid_wav(wav, RATE) for wav, _ in jobs[0].waves())


def test_compact_recovery_cli(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_text("Chapter 1\n\nOne line.\n\nChapter 2\n\nAnother line.")
    out = tmp_path / "out"
    cache = tmp_path / "cache"
    args = ["audiobook.py", str(source), "--engine", "qwen", "--device", "cuda",
            "--qwen-decoder", "staged", "--format", "wav", "--split", "--sync-text",
            "--continuous-context", "--compact-cache", "--out", str(out), "--cache-dir", str(cache)]
    monkeypatch.setattr(audiobook, "engine_version", lambda _: "test")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *a: "cuda")
    monkeypatch.setattr(audiobook, "qwen_precision", lambda *a: "float32")
    monkeypatch.setattr(staged, "generate_tokens", lambda *a: tokens())
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **k: object())
    monkeypatch.setattr(audiobook, "QwenGpuDecoder", lambda *a: SimpleNamespace(decode=lambda t: AUDIO))
    monkeypatch.setattr(sys, "argv", args)
    assert audiobook.main() == 0
    root = next(cache.glob("_chapters_source/*"))
    original = {f.name: f.read_bytes() for f in out.rglob("*") if f.is_file()}
    assert len(list(root.rglob("*.npz"))) == 2
    assert not list(root.rglob("*.wav"))
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **k: pytest.fail("must reuse tokens"))
    monkeypatch.setattr(sys, "argv", args + ["--cached-only"])
    with pytest.raises(SystemExit):
        audiobook.main()
    monkeypatch.setattr(sys, "argv", args + ["--keep-cache"])
    assert audiobook.main() == 0
    assert len(list(root.rglob("*.wav"))) == 4
    assert original == {f.name: f.read_bytes() for f in out.rglob("*") if f.is_file()}

    def fail(*args):
        raise ValueError("invalid output")
    monkeypatch.setattr(sys, "argv", args)
    with monkeypatch.context() as failure:
        failure.setattr(audiobook, "validate_audio", fail)
        assert audiobook.main() == 1
    assert len(list(root.rglob("*.wav"))) == 4
    assert original == {f.name: f.read_bytes() for f in out.rglob("*") if f.is_file()}

    # A cache created before automatic compaction has no opt-in marker.
    (root / ".compact").unlink()
    assert audiobook.main() == 0
    assert len(list(root.rglob("*.wav"))) == 4
    monkeypatch.setattr(sys, "argv", args + ["--no-keep-cache", "--cached-only"])
    assert audiobook.main() == 0
    assert root.is_dir()
    monkeypatch.setattr(sys, "argv", args + ["--no-keep-cache"])
    assert audiobook.main() == 0
    assert not root.exists()


def test_context_exhaustion_never_returns_partial_tokens():
    from qwen_fast import combine_codes, CONTEXT
    with pytest.raises(ValueError, match="context exhausted"):
        combine_codes([1, 2], [0], CONTEXT - 2)
    with pytest.raises(ValueError, match="no reference or speech"):
        combine_codes(None, [0], 200)


def test_qwen_profile_cache_isolation(tmp_path, monkeypatch, capsys):
    source = tmp_path / "story.txt"
    source.write_text("One fine day, the sun rose.")
    ref = tmp_path / "voice.wav"
    save_wav(ref)
    ref.with_suffix(".txt").write_text("A reference.")
    monkeypatch.setattr(audiobook, "engine_version", lambda _: "normal")
    monkeypatch.setattr(audiobook, "version", lambda _: "fast")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *a: "cuda")
    monkeypatch.setattr(audiobook, "qwen_precision", lambda *a: "float32")
    def status(*options):
        monkeypatch.setattr(sys, "argv", [
            "audiobook.py", str(source), "--cache-dir", str(tmp_path / "work"),
            "--engine", "qwen", "--cache-status", "--qwen-reference", str(ref),
            "--qwen-decoder", "staged", "--qwen-dtype", "float32",
            "--qwen-base-text-mode", "streaming", *options])
        assert audiobook.main() == 0
        return capsys.readouterr().out.split("Cache: ")[-1].splitlines()[0]
    original = status()
    assert status("--fast", "--no-fast") == original
    assert status("--bitrate", "64") == original
    small = ("--qwen-size", "0.6b")
    assert len({original, status("--fast"), status(*small), status("--fast", *small)}) == 4
    assert not (tmp_path / "work").exists()
    with pytest.raises(SystemExit):
        status("--fast", "--reuse-cpu-cache")


def test_context_retry_is_resumable_without_renumbering_siblings(tmp_path):
    # Use a fresh job after interruption, just as a new CLI process would.
    first = "A quiet morning. " * 15
    second = "The day wore on. " * 14
    original = first.strip() + "\n\n" + second.strip()

    def make_job():
        return job(tmp_path, 1, ["Before", original, "After"])

    chapter = make_job()
    before, parent, after = [p for p, _ in chapter.waves()]
    staged.save_tokens(after.with_suffix(".npz"), tokens(3))
    calls = []

    def generate(text):
        calls.append(text)
        if text == original:
            raise staged.ContextExhausted("out of positions")
        if text == second.strip() and calls.count(text) == 1:
            raise KeyboardInterrupt
        return tokens()

    talker = lambda: SimpleNamespace(tokens=generate)
    decoder = lambda: SimpleNamespace(decode=lambda saved: AUDIO)
    with pytest.raises(KeyboardInterrupt):
        staged.prepare_audio([chapter], RATE, talker, decoder)
    assert calls == ["Before", original, first.strip(), second.strip()]
    assert not parent.with_suffix(".npz").exists()
    chapter = make_job()
    assert [wav for wav, _ in chapter.waves()][::3] == [before, after]
    status = staged.cache_status([chapter], tmp_path, RATE)
    assert status["token_only_segments"] == 3 and status["missing_segments"] == 1
    staged.prepare_audio([chapter], RATE, talker, decoder)
    assert calls == ["Before", original, first.strip(), second.strip(), second.strip()]
    assert all(valid_wav(p, RATE) for p, _ in chapter.waves())
    assert not parent.exists()


def test_nested_split_and_short_context_failure(tmp_path):
    text = " ".join(["word"] * 95)
    chapter = job(tmp_path, 1, [text])

    def generate(part):
        if len(part) > 100:
            raise staged.ContextExhausted("too long")
        return tokens()

    staged.prepare_audio([chapter], RATE, lambda: SimpleNamespace(tokens=generate),
                         lambda: SimpleNamespace(decode=lambda t: AUDIO))
    assert " ".join(c.text for _, c in chapter.waves()) == text
    assert all(len(c.text) <= 100 and valid_wav(w, RATE) for w, c in chapter.waves())
    assert chapter.waves()[-1][1].pause == .1

    def always_fail(text):
        raise staged.ContextExhausted("too long")

    with pytest.raises(staged.ContextExhausted, match="shorter voice reference"):
        staged.prepare_audio([job(tmp_path, 2, ["Hi"])], RATE,
                             lambda: SimpleNamespace(tokens=always_fail), object)
    assert not (tmp_path / "segments_0002").exists()


def test_split_sync_audit_compaction_and_decode_only_rebuild(tmp_path, monkeypatch):
    import qwen_fast
    from narration import chapter_audit_entries
    ref = tmp_path / "voice.wav"
    save_wav(ref)
    ref.with_suffix(".txt").write_text("Reference.")
    source = tmp_path / "story.txt"
    part1 = ("The air felt warmer. " * 12).strip()
    part2 = ("The lake grew dark. " * 13).strip()
    source.write_text(part1 + "\n\n" + part2)
    rules = tmp_path / "pronounce.json"
    rules.write_text(json.dumps({"lake": "laik"}))
    out, cache = tmp_path / "out", tmp_path / "cache"
    args = ["audiobook.py", str(source), "--engine", "qwen", "--fast", "--qwen-reference", str(ref),
            "--device", "cuda", "--qwen-decoder", "staged", "--qwen-dtype", "float32",
            "--format", "wav", "--split", "--sync-text", "--continuous-context",
            "--compact-cache", "--out", str(out), "--cache-dir", str(cache),
            "--paragraph-pause", "0.3", "--pronunciations", str(rules)]
    monkeypatch.setattr(audiobook, "version", lambda _: "fast")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *a: "cuda")
    monkeypatch.setattr(audiobook, "qwen_precision", lambda *a: "float32")
    monkeypatch.setattr(audiobook, "load_engine", lambda *a, **k: SimpleNamespace(text_mode=a[10]))
    modes = []

    def build_talker(engine):
        modes.append(engine.text_mode)
        def generate(text):
            if len(text) > 320:
                raise staged.ContextExhausted("long")
            return tokens()
        return SimpleNamespace(tokens=generate)
    monkeypatch.setattr(qwen_fast, "GraphTalker", build_talker)
    monkeypatch.setattr(audiobook, "QwenGpuDecoder", lambda *a: SimpleNamespace(decode=lambda t: AUDIO))
    entries = []
    def audit(*a, **kw):
        result = chapter_audit_entries(*a, **kw)
        entries.append(result)
        return result
    monkeypatch.setattr(audiobook, "chapter_audit_entries", audit)
    monkeypatch.setattr(sys, "argv", args)
    assert audiobook.main() == 0
    assert modes == ["full"]
    assert [e["expected"] for e in entries[0]] == [part1, part2.replace("lake", "laik")]
    assert [e["start_seconds"] for e in entries[0]] == [0., .4]
    sync = json.loads(next(out.rglob("*.sync.json")).read_text())
    assert [s["text"] for s in sync["segments"]] == [part1, part2]
    assert sync["segments"][1]["start_ms"] == 400
    assert sync["segments"][1]["spoken_text"] == part2.replace("lake", "laik")
    assert not list(cache.rglob("*.wav"))
    assert len(list(cache.rglob("*.npz"))) == 2
    monkeypatch.setattr(sys, "argv", args + ["--keep-cache"])
    assert audiobook.main() == 0
    assert modes == ["full"] and entries[0] == entries[1]
    assert json.loads(next(out.rglob("*.sync.json")).read_text()) == sync


@pytest.mark.parametrize("preview", [False, True])
def test_faster_qwen_auto_resumes_only_matching_incremental_cache(tmp_path, monkeypatch, capsys, preview):
    source = tmp_path / "story.txt"
    source.write_text("This is a very short book.")
    ref = tmp_path / "voice.wav"
    save_wav(ref)
    ref.with_suffix(".txt").write_text("Reference.")
    monkeypatch.setattr(audiobook, "version", lambda _: "fast")
    monkeypatch.setattr(audiobook, "resolve_device", lambda *a: "cuda")
    monkeypatch.setattr(audiobook, "qwen_precision", lambda *a: "float32")
    args = ["audiobook.py", str(source), "--cache-dir", str(tmp_path / "work"),
            "--engine", "qwen", "--fast", "--qwen-reference", str(ref),
            "--qwen-decoder", "staged", "--qwen-dtype", "float32", "--out", str(tmp_path / "out")]
    if preview:
        args += ["--preview", "4"]

    def status(*options):
        monkeypatch.setattr(sys, "argv", args + ["--cache-status", *options])
        assert audiobook.main() == 0
        return Path(capsys.readouterr().out.split("Cache: ")[-1].splitlines()[0])

    full = status("--qwen-base-text-mode", "full")
    old_args = ["--qwen-base-text-mode", "streaming"]
    old = status(*old_args)
    assert old != full and status() == full
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(audiobook, "prepare_audio", interrupt)
    monkeypatch.setattr(sys, "argv", args + old_args)
    assert audiobook.main() == 130
    assert status() == old
    assert status("--qwen-base-text-mode", "full") == full and not full.exists()
    assert status("--sentence-pause", "0.8") != old
    monkeypatch.setattr(sys, "argv", args + ["--qwen-base-text-mode", "full"])
    assert audiobook.main() == 130
    assert status() == full and status(*old_args) == old
