from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from audit_audio import compare_text, audit


def test_audit_ignores_punctuation_and_spelling_variants():
    result = compare_text("Chapter 1. The counsellors spoke with honour.",
                          "Chapter one, the counselors spoke with honor!")
    assert result["status"] == "pass"


def test_audit_detects_repeated_phrase():
    result = compare_text("She opened the front door and walked toward the station.",
                          "She opened the front door and walked toward the station. Opened the front door.")
    assert result["status"] == "review"
    assert result["differences"] == [{"type": "insert", "expected": "", "heard": "opened the front door", "count": 4}]


def test_audit_detects_missing_phrase_and_empty_audio():
    result = compare_text("She opened the front door and walked toward the station.",
                          "She opened the station.")
    assert result["status"] == "review"
    assert compare_text("Chapter one", "")["status"] == "review"


def test_one_rare_word_substitution_is_minor_not_proof_of_pronunciation_error():
    result = compare_text("I am by birth a Genevese, and my family is one of the most distinguished.",
                          "I am by birth a Genovese, and my family is one of the most distinguished.")
    assert result["status"] == "minor"


def test_audit_report_retains_chapter_time_without_temporary_paths(tmp_path):
    src = tmp_path / "seg.wav"
    entries = [{"chapter": "Letter 1", "segment": 2, "start_seconds": 12.5,
                "duration_seconds": 8.0, "audio": str(src), "expected": "She smiled."}]
    report = audit(entries, lambda path: "She smiled.")
    assert report["summary"] == {"pass": 1, "minor": 0, "review": 0}
    assert report["segments"][0]["start_seconds"] == 12.5
    assert "audio" not in report["segments"][0]


def test_audit_reuses_transcript_for_exact_audio_only(tmp_path):
    src = tmp_path / "seg.wav"
    src.write_bytes(b"example audio")
    entries = [{"chapter": "A", "audio": str(src), "expected": "She smiled."}]
    calls = []
    def transcribe(path):
        calls.append(path)
        return "She smiled."
    cache = tmp_path / "checkpoints"
    for _ in range(2):
        assert audit(entries, transcribe, cache=cache, model_key="model-a")["summary"]["pass"] == 1
    assert len(calls) == 1
    audit(entries, transcribe, cache=cache, model_key="model-b")
    assert len(calls) == 2
    src.write_bytes(b"different audio")
    audit(entries, transcribe, cache=cache, model_key="model-a")
    assert len(calls) == 3


def test_replay_check_flags_audio_even_if_whisper_dropped_the_repeat(monkeypatch):
    import numpy as np
    import audit_audio

    rng = np.random.default_rng(3)
    def phrase():
        # Non-stationary audio with a varying amplitude envelope.
        gain = np.repeat(rng.uniform(.01, .5, size=50), 1600)
        return (gain * rng.normal(size=gain.size)).astype(np.float32)

    first, second = phrase(), phrase()
    assert audit_audio.repeated_audio(np.zeros(160000)) is None
    assert audit_audio.repeated_audio(np.concatenate([first, second])) is None
    assert audit_audio.repeated_audio(np.tile(first, 20)) is None  # chapter fallback
    audio = np.concatenate([first, np.zeros(1600), first * .7, second])
    monkeypatch.setattr(audit_audio, "load_audio", lambda _: audio)
    report = audit([{"audio": "clip.wav", "expected": "The sun rose."}],
                   lambda _: "The sun rose.", check_audio=True)
    segment = report["segments"][0]
    assert report["summary"]["review"] == 1
    assert segment["differences"] == []
    repeat = segment["possible_replay"]
    assert abs(repeat["second_seconds"] - repeat["first_seconds"] - 5.1) < .02
    light = audit_audio.audio_checks([dict(audio="sample.wav", duration_seconds=len(audio)/16000,
                                           chapter="A", segment=1)])
    assert light["segments"][0]["start_seconds"] == 0
    assert light["summary"]["review"] == 1 and light["transcribed"] == 0
    assert light["segments"][0]["possible_replay"] == repeat
    assert "heard" not in light["segments"][0]


def test_mixed_audit_interruption_resume_and_eta(tmp_path, capsys, monkeypatch):
    import hashlib
    import json
    import pytest
    import audit_audio

    entries = []
    for i in range(5):
        clip = tmp_path / f"{i}.wav"
        clip.write_bytes(bytes([i]))
        entries.append({"audio": str(clip), "expected": str(i)})
    cache = tmp_path / "cache"
    cache.mkdir()
    # Build the original checkpoint independently of the new cache reader.
    model = "large-v3:faster-whisper-1.2.1:v1"
    digest = hashlib.sha256(bytes([0])).hexdigest()
    key = hashlib.sha256(f"{model}:{digest}".encode()).hexdigest()
    legacy = cache / f"{key}.json"
    legacy.write_text(json.dumps("0"))
    calls = []

    def transcribe(path):
        calls.append(path.stem)
        if path.stem == "2":
            raise KeyboardInterrupt()
        return path.stem

    with pytest.raises(KeyboardInterrupt):
        audit(entries, transcribe, cache=cache, device="cuda", model_key=model)
    assert calls == ["1", "2"]
    assert legacy.read_text() == '"0"'
    assert len(list(cache.glob("*.json"))) == 2
    calls.clear()
    ticks = iter(range(10))
    monkeypatch.setattr(audit_audio.time, "monotonic", lambda: next(ticks))
    report = audit(entries, lambda p: calls.append(p.stem) or p.stem, cache=cache,
                   device="cpu", model_key=model, show_progress=True)
    assert calls == ["2", "3", "4"]
    assert report["restored"] == 2
    assert report["transcribed"] == 3
    assert [s["transcript_device"] for s in report["segments"]] == ["cpu", "cuda", "cpu", "cpu", "cpu"]
    log = capsys.readouterr().out
    assert "2/5 transcripts restored" in log
    assert "4/5 (2 restored, 2 new, 1 left)" in log
    assert "ETA 0:00:01" in log
    assert "checked 5/5" in log


def test_auto_only_falls_back_on_gpu_failures(monkeypatch):
    import signal
    from types import SimpleNamespace
    import audit_audio

    runs = []
    monkeypatch.setattr(audit_audio, "verify", lambda args, device: runs.append(device) or 0)
    def worker(cmd, env):
        assert "--cuda-worker" in cmd
        runs.append("cuda")
        return SimpleNamespace(returncode=code)
    monkeypatch.setattr(audit_audio.subprocess, "run", worker)
    base = ["--manifest", "input", "--out", "output"]
    for code in (75, -signal.SIGABRT, -signal.SIGSEGV):
        runs.clear()
        assert audit_audio.main(base) == 0
        assert runs == ["cuda", "cpu"]
    for code in (0, 1, -signal.SIGINT):
        runs.clear()
        assert audit_audio.main(base) == (130 if code == -signal.SIGINT else code)
        assert runs == ["cuda"]
    code = 75
    runs.clear()
    assert audit_audio.main(base + ["--device", "cuda"]) == 75
    assert runs == ["cuda"]
    runs.clear()
    assert audit_audio.main(base + ["--device", "cpu"]) == 0
    assert runs == ["cpu"]


def test_model_error_mid_generation_reuses_completed_checkpoints(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import audit_audio

    entries = []
    for i in range(2):
        path = tmp_path / f"{i}.wav"
        path.write_bytes(bytes([i]))
        entries.append({"expected": path.stem, "audio": str(path)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    out = tmp_path / "report.json"
    args = ["--manifest", str(manifest), "--out", str(out), "--cache", str(tmp_path / "cache")]
    calls = []

    class FakeWhisper:
        def __init__(self, model, device, compute_type, **kwargs):
            self.device = device
            assert compute_type == {"cuda": "int8_float32", "cpu": "int8"}[device]

        def transcribe(self, audio, **kwargs):
            assert kwargs == {"beam_size": 3, "condition_on_previous_text": False}
            def segments():
                calls.append((self.device, audio))
                if self.device == "cuda" and audio == "1":
                    raise RuntimeError("CUDA out of memory")
                yield SimpleNamespace(text=audio)
            return segments(), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(audit_audio, "version", lambda _: "test")
    monkeypatch.setattr(audit_audio, "load_audio", lambda path: path.stem)
    assert audit_audio.main(args + ["--cuda-worker"]) == 75
    assert not out.exists()
    assert audit_audio.main(args + ["--device", "cpu"]) == 0
    assert calls == [("cuda", "0"), ("cuda", "1"), ("cpu", "1")]
    assert json.loads(out.read_text())["summary"]["pass"] == 2
    assert audit_audio.main(args + ["--cuda-worker"]) == 0
    assert len(calls) == 3


def test_listening_cues_are_advisory_and_survive_cached_transcripts(tmp_path, monkeypatch):
    import numpy as np
    import audit_audio

    # Four ordinary levels, a whisper and a loud outlier. Ignore boundary
    # padding and a normal short pause, retain a long gap inside speech.
    tone = np.sin(2 * np.pi * 220 * np.arange(32000) / 16000).astype(np.float32)
    other = np.sin(2 * np.pi * 750 * np.arange(32000) / 16000).astype(np.float32)
    normal = np.concatenate([tone, np.zeros(16000), other])
    gap = np.concatenate([np.zeros(48000), tone, np.zeros(56000), other, np.zeros(48000)])
    clips = [normal * level for level in (.1, .12, .09, .01, .6)] + [gap * .1]
    entries = []
    for i, audio in enumerate(clips):
        path = tmp_path / f"{i}.wav"
        path.write_bytes(bytes([i]))
        entries.append(dict(audio=str(path), expected="A sentence.", chapter="One", segment=i + 1,
                            start_seconds=15 * i, duration_seconds=len(audio) / 16000))
    monkeypatch.setattr(audit_audio, "load_audio", lambda path: clips[int(path.stem)])
    first = audit(entries, lambda _: "A sentence.", cache=tmp_path, check_audio=True)
    resumed = audit(entries, lambda _: sys.exit("expected cached transcript"), cache=tmp_path, check_audio=True)
    assert resumed["restored"] == len(entries)
    assert first["summary"] == {"pass": 6, "minor": 0, "review": 0}
    warnings = first["listening_warnings"]
    assert warnings == resumed["listening_warnings"]
    assert warnings == audit_audio.audio_checks(entries)["listening_warnings"]
    assert [item["type"] for item in warnings] == ["level_outlier", "level_outlier", "long_silence"]
    assert warnings[0]["difference_db"] == -20 and warnings[0]["segment"] == 4
    assert warnings[1]["difference_db"] > 15
    assert warnings[2] == dict(chapter="One", segment=6, type="long_silence",
                               start_seconds=80., duration_seconds=3.5)


def test_listening_checks_skip_short_and_chapter_length_clips():
    import numpy as np
    from audit_audio import listening_metrics, listening_warnings
    assert listening_metrics(np.zeros(16000)) == (None, [])
    assert listening_metrics(np.zeros(91 * 16000)) == (None, [])
    assert listening_metrics(np.zeros(4 * 16000)) == (None, [(0., 4.)])
    assert listening_warnings([({}, -12., []), ({}, -35., [])]) == []


def test_english_has_a_separate_cache_and_preserves_automatic(tmp_path, monkeypatch):
    import json
    import audit_audio
    from types import SimpleNamespace

    calls = []
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **options):
            assert options["beam_size"] == 3 and not options["condition_on_previous_text"]
            calls.append(options.get("language"))
            return [SimpleNamespace(text="sample")], None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(audit_audio, "version", lambda _: "test")
    monkeypatch.setattr(audit_audio, "load_audio", lambda path: path.stem)
    path = tmp_path / "clip.wav"
    path.write_bytes(b"mock")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"audio": str(path), "expected": "sample"}]))
    args = ["--manifest", str(manifest), "--out", str(tmp_path / "out.json"),
            "--cache", str(tmp_path / "cache"), "--device", "cpu"]
    for extra in ([], ["--language", "en"], [], ["--language", "en"]):
        assert audit_audio.main(args + extra) == 0
    assert calls == [None, "en"]
    assert audit_audio.transcript_key("large-v3", None) == "large-v3:faster-whisper-test:v1"
