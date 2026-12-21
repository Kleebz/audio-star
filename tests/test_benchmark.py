"""Guard and pipeline checks using synthetic telemetry, codes and waveforms."""
from contextlib import nullcontext
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark as b
import bench_qwen as q
import qwen_staged as staged

COOL = [0., 60., 49., 500., 5., 10., None, None, None, 0, 0, 10000.]


def test_archive_energy_and_missing_readings():
    rows = [[0, 50, 46, 650, 30, 100], [10, 60, 52, 800, 50, 200], [30, 58, 54, 780, 25, 100]]
    result = b.summarize(rows, 60)
    assert result["gpu_wh"] == 1.25
    assert result["gpu_wh_per_audio_hour"] == 75
    assert result["peak_used_mib"] == 800
    assert result["peak_fan_pct"] is None
    assert b.summarize([r[:-1] for r in rows], 60)["gpu_wh"] is None


@pytest.mark.parametrize("index,value", [(1, 85), (2, 80), (10, 1), (9, 1), (11, 760)])
def test_stop_limits(index, value):
    row = COOL.copy()
    row[index] = value
    with pytest.raises(ValueError):
        b.guard(row)


def test_kills_worker_and_saves_record_on_overheat(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "cooldown", lambda: COOL)
    monkeypatch.setattr(b, "sample", lambda start: [1., 89., *COOL[2:]])
    monkeypatch.setattr(b, "recovery_samples", lambda start: [[2., 83., *COOL[2:]]])
    with pytest.raises(ValueError, match="Stopped"):
        b.supervise([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, 31, 9000)
    record = b.read(tmp_path / "telemetry.json")
    assert record["samples"][-1][1] == 89
    assert record["recovery"][0][1] == 83


def test_never_loads_with_too_little_free_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "cooldown", lambda: COOL)
    with pytest.raises(ValueError, match="Insufficient"):
        b.supervise([], tmp_path, 30, 10240)


@pytest.mark.parametrize("stage", ["generation", "decode"])
def test_skipped_pair_records_shortfall_in_report(stage, tmp_path, monkeypatch):
    cuda = SimpleNamespace(mem_get_info=lambda: (1800 << 20, 11000 << 20),
                           memory_allocated=lambda: 7000 << 20,
                           max_memory_allocated=lambda: 7400 << 20)

    def stopped_worker(cmd, folder, timeout, minimum):
        q.check_trial_memory(cuda, folder, {"trials": [{"tokens_s": 64.}, {}]}, stage)
        pytest.fail("Worker continued with insufficient VRAM")

    monkeypatch.setattr(b, "OUTPUT", tmp_path)
    monkeypatch.setattr(b, "inventory", lambda python: {})
    monkeypatch.setattr(b, "model_slot", nullcontext)
    monkeypatch.setattr(b, "supervise", stopped_worker)
    assert b.main(["pairs", "--supervised", "--panel", "open"]) == 1
    report = b.read(next(tmp_path.glob("*/report.json")))
    assert report["status"] == "failed"
    assert f"paired {stage}" in report["error"]
    assert report["partial_trials"] == [
        {"tokens_s": 64.}, {stage + "_memory": {"free_mib": 1800, "required_mib": 1936}}]


def test_audit_controls_and_blind_cache(tmp_path, monkeypatch):
    import soundfile as sf
    clips = [tmp_path / f"{i}.wav" for i in range(2)]
    for i, path in enumerate(clips):
        sf.write(path, .1 * np.sin(np.arange(8000 * (15 + i)) * .2), 8000)
    calls = []

    def supervise(cmd, folder, *args):
        calls.append(cmd)
        entries = b.read(Path(cmd[cmd.index("--manifest") + 1]))
        assert len(entries) == 11 and entries[3]["duration_seconds"] > 30
        assert entries[4]["sha256"] == entries[2]["sha256"]
        assert entries[4]["expected"] == entries[3]["expected"]
        assert entries[5]["duration_seconds"] > entries[3]["duration_seconds"]
        b.save(folder / "audit.json", dict(language=folder.name, segments=[dict(e, status="pass") for e in entries],
                                          transcription_seconds=[3.] + [1.] * 10, restored=0, load_seconds=2.))
        return []
    monkeypatch.setattr(b, "supervise", supervise)
    result = {}
    b.audit_experiment(tmp_path, SimpleNamespace(clips=clips, repeat=2, audit_device="cuda"), result)
    assert "--language" not in calls[0] and calls[1][-2:] == ["--language", "en"]
    assert result["control_reviews_needed"]
    assert result["auto"]["trials"][0]["missed_controls"] == ["omission", "repeat"]
    assert result["en"]["warm_summary"]["transcription_s"]["median"] == 5
    assert all("--offline" in cmd and "--cache" not in cmd for cmd in calls)


def test_pair_capture_trim_and_wrong_order(monkeypatch):
    class Tensor:
        def __init__(self, n):
            self.n = n
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return np.full((self.n, 16), self.n, dtype=np.int64)

    tokenizer = SimpleNamespace(decode=lambda _: pytest.fail("unexpected decode"))
    engine = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(speech_tokenizer=tokenizer)),
                             reference_prompt=[SimpleNamespace(ref_code=np.zeros((1, 16)))],
                             synthesize=lambda texts: tokenizer.decode([{"audio_codes": Tensor(len(t))} for t in texts]))
    codes = staged.generate_standard(engine, ["first", "second"])
    assert [len(t.codes) for t in codes] == [5, 6]
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_numpy=lambda x: x))
    tokenizer.decode = lambda items: ([np.arange(len(i["audio_codes"]) * 10) for i in items], 24000)
    waves = staged.decode_group(tokenizer, codes, 1.)
    assert [len(w) for w in waves] == [40, 50]
    assert q.check_pair(waves, waves) == pytest.approx([1., 1.])
    with pytest.raises(ValueError, match="length"):
        q.check_pair(waves, waves[::-1])
    tokenizer.decode = lambda items: ([], 24000)
    with pytest.raises(ValueError, match="number"):
        staged.decode_group(tokenizer, codes, 1.)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_fake_pair_worker_full_export(tmp_path, monkeypatch):
    import engines
    cuda = SimpleNamespace(get_device_name=lambda _: "mock", reset_peak_memory_stats=lambda: None,
                           mem_get_info=lambda: (5000 << 20, 11000 << 20),
                           max_memory_allocated=lambda: 0, memory_allocated=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, manual_seed=lambda seed: None))
    monkeypatch.setattr(engines, "load_engine", lambda *args, **kw: object())
    def token(engine, text):
        return staged.SpeechTokens(np.full((30, 16), len(text), dtype=np.int64), 2)
    def tone(t):
        return np.sin(np.arange(9600) * t.codes[0, 0] / 2000.) * .25
    monkeypatch.setattr(staged, "generate_tokens", token)
    monkeypatch.setattr(staged, "generate_standard", lambda e, texts: [token(e, t) for t in texts])
    monkeypatch.setattr(staged, "decode_group", lambda decoder, codes, speed: list(map(tone, codes)))
    monkeypatch.setattr(staged, "QwenGpuDecoder", lambda *args: SimpleNamespace(tokenizer=None, decode=tone))
    monkeypatch.setattr(staged, "release_cuda", lambda: None)
    q.run(tmp_path, "pairs", 1, False)
    report = b.read(tmp_path / "workload.json")
    assert len(report["trials"]) == 2
    assert (tmp_path / "1/comparison.m4b").is_file()
    assert len(b.read(tmp_path / "1/manifest.json")) == 4
    assert all(len(text) <= 550 for _, text in q.passages(True))


def test_blind_review_uses_unlabelled_lossless_copies_and_rejects_different_text(tmp_path):
    import soundfile as sf

    takes = [tmp_path / "standard", tmp_path / "fast"]
    for i, take in enumerate(takes):
        take.mkdir()
        path = take / "prose.wav"
        sf.write(path, .1 * np.sin(np.arange(1000 + i) * .2), 24000)
        b.save(take / "manifest.json", [dict(audio=str(path), expected="Read this.", chapter="short")])
    folder = tmp_path / "trial"
    folder.mkdir()
    assert b.blind_review(folder, takes) == 1
    key = b.read(folder / "key.json")
    assert set(key.values()) == {str(take / "prose.wav") for take in takes}
    assert {p.name for p in (folder / "listen").iterdir()} == {"01-A.wav", "01-B.wav", "review.md"}
    for name, src in key.items():
        np.testing.assert_array_equal(sf.read(src)[0], sf.read(folder / "listen" / name)[0])
    sheet = (folder / "listen/review.md").read_text()
    assert "Read this." in sheet and not any(take.name in sheet for take in takes)
    b.save(takes[0] / "manifest.json", [dict(expected="Other text.", chapter="short")])
    with pytest.raises(ValueError, match="matching"):
        b.blind_review(tmp_path, takes)


def test_archive_only_reuses_exact_automatic_transcripts(tmp_path, monkeypatch):
    import audit_audio
    import soundfile as sf
    monkeypatch.setattr(audit_audio, "version", lambda name: "test")
    archive = tmp_path / "history"
    cache = archive / "aud"
    cache.mkdir(parents=True)
    for name in ("base", "fast"):
        for i, text in enumerate(b.SAMPLES):
            clip = archive / f"{name}-{i}.wav"
            sf.write(clip, .1 * np.sin(np.arange((15 + i) * 8000) * .2), 8000)
            key = audit_audio.transcript_key("large-v3", None)
            target, _, _ = audit_audio.checkpoint(clip, cache, key, "cuda")
            b.save(target, (b.ROOT / "samples" / (text + ".txt")).read_text())
    before = {p: p.stat().st_mtime_ns for p in archive.rglob("*")}
    result = b.archive_controls(tmp_path, archive)
    assert {p: p.stat().st_mtime_ns for p in archive.rglob("*")} == before
    for observations in result.values():
        assert observations["prose"]["recognition"]["status"] == "pass"
        assert observations["omission"]["recognition"]["status"] == "review"
        assert observations["long"]["recognition"] is None
        assert observations["repeat"]["recognition"] is None


def test_control_diagnostics_distinguish_asr_from_replay():
    controls = [dict(chapter=kind, status="review" if kind in ("omission", "repeat") else "minor")
                for kind in ("prose", "dialogue", "long", "omission", "repeat")]
    actual = [dict(c) for c in controls]
    actual[-1]["possible_replay"] = {"first_seconds": 0.}
    report = b.summarize_controls(actual, controls)
    assert report["replay_detected"] and not report["missed_controls"] and not report["other_reviews"]
    actual[2]["status"] = "review"
    actual[3]["status"] = "pass"
    report = b.summarize_controls(actual, controls)
    assert report["missed_controls"] == ["omission"] and report["other_reviews"] == ["long"]
    with pytest.raises(ValueError, match="reordered"):
        b.summarize_controls(actual[::-1], controls)


def test_cpu_model_requires_supervision_too(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "OUTPUT", tmp_path)
    with pytest.raises(SystemExit, match="2"):
        b.main(["audit", "--clips", "first", "second", "--audit-device", "cpu"])
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="local Linux monitoring")
def test_only_one_live_comparison_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "OUTPUT", tmp_path)
    with b.model_slot():
        with pytest.raises(ValueError, match="already in progress"), b.model_slot():
            pytest.fail("a concurrent comparison must not start")
    with b.model_slot():
        assert (tmp_path / ".model.lock").exists()


@pytest.mark.parametrize("panel", ["open", "mesh", "honeycomb", "closed"])
def test_report_preserves_the_panel_configuration(tmp_path, monkeypatch, panel):
    monkeypatch.setattr(b, "OUTPUT", tmp_path)
    monkeypatch.setattr(b, "smoke", lambda *args: None)
    assert b.main(["smoke", "--panel", panel]) == 0
    assert b.read(next(tmp_path.glob("*/report.json")))["panel"] == panel


def test_whisper_batches_keep_boundaries_and_route_long_clips_to_standard():
    import bench_whisper
    waves = [np.full(n, i + 1., dtype=np.float32) for i, n in enumerate((11999, 480001, 12003, 480000))]
    seen = []
    class Normal:
        def transcribe(self, audio, **options):
            assert len(audio) > 480000 and options["language"] == "en" and options["beam_size"] == 3
            assert options["condition_on_previous_text"] is False
            return [SimpleNamespace(text=str(int(audio[0])))], None
    class Batch:
        def transcribe(self, audio, clip_timestamps, batch_size, **options):
            assert not options["vad_filter"] and not options["without_timestamps"]
            assert options["language"] == "en" and options["beam_size"] == 3
            assert not options["condition_on_previous_text"]
            assert len(clip_timestamps) <= batch_size == 2
            seen.append(len(clip_timestamps))
            out = []
            for clip in clip_timestamps:
                start = int(clip["start"] * 16000)
                end = int(clip["end"] * 16000)
                wave = audio[start:end]
                i = int(wave[0])
                np.testing.assert_array_equal(wave, waves[i-1])
                out.append(SimpleNamespace(seek=clip["start"] * 100, text=str(i)))
            return reversed(out), None
    transcripts, timing = bench_whisper.transcribe(Normal(), Batch(), waves, 2)
    assert transcripts == ["1", "2", "3", "4"]
    assert timing["short_clips"] == 3 and timing["long_clips"] == 1
    assert seen == [2, 1]


def test_whisper_rejects_unknown_clip_offset():
    import bench_whisper
    batch = SimpleNamespace(transcribe=lambda *args, **kw: ([SimpleNamespace(seek=77, text="wrong")], None))
    with pytest.raises(ValueError, match="offset"):
        bench_whisper.transcribe(None, batch, [np.ones(2000)], 4)


def test_whisper_trial_reuses_same_clips_reports_changed_ratings(tmp_path, monkeypatch):
    controls = [dict(chapter=name, duration_seconds=10.) for name in
                ("prose", "dialogue", "omission", "repeat", "long")]
    monkeypatch.setattr(b, "whisper_controls", lambda *args: controls)
    sizes = []

    def fake_worker(command, folder, timeout, minimum):
        assert b.read(folder.parent / "manifest.json") == controls
        size = int(command[-2])
        sizes.append(size)
        b.save(folder / "workload.json", dict(trials=[dict(short_s=1, transcription_s=2)]))
        segments = [dict(chapter=item["chapter"], heard="test", status="pass") for item in controls]
        segments[2]["status"] = "review"
        segments[3].update(status="review", possible_replay={"first_seconds": 0.})
        if size == 4:
            segments[1].update(status="minor", heard="text")
        b.save(folder / "audit-0.json", dict(segments=segments))
        return [COOL, [1., *COOL[1:]]]

    monkeypatch.setattr(b, "supervise", fake_worker)
    result = {}
    b.whisper_experiment(tmp_path, SimpleNamespace(repeat=1, clips=[], takes=[]), result)
    assert sizes == [0, 4, 8]
    assert result["batch-4"]["trials"][0]["rating_differences"] == ["dialogue"]
    assert result["batch-4"]["trials"][0]["transcript_differences"] == ["dialogue"]
    assert result["batch-8"]["trials"][0]["missed_controls"] == []


def test_short_and_sustained_spikes_use_elapsed_time():
    events = []
    for seconds, cpu in [(0, 85), (.52, 87), (2.9, 84), (7, 86), (9.94, 85)]:
        b.guard([seconds, cpu, *COOL[2:]], events=events)
    assert events[0] == dict(first_s=0, last_s=.52, peak_c=87, below_s=2.9)
    assert events[1]["below_s"] is None
    with pytest.raises(ValueError, match="sustained"):
        b.guard([10., 85, *COOL[2:]], events=events)


def test_repeated_spikes_and_rolling_window():
    events = []
    for seconds in (0, 44, 61):
        b.guard([seconds, 86, *COOL[2:]], events=events)
        b.guard([seconds + .5, 84, *COOL[2:]], events=events)
    with pytest.raises(ValueError, match="repeated"):
        b.guard([65., 85, *COOL[2:]], events=events)


@pytest.mark.parametrize("index,value", [(1, 89), (2, 80), (10, 1), (9, 1), (11, 767)])
def test_live_spike_grace_never_masks_emergency(index, value):
    row = [0., 87., *COOL[2:]]
    row[index] = value
    with pytest.raises(ValueError, match="Stopped"):
        b.guard(row, events=[])


def test_cooldown_requires_consecutive_idle_samples(monkeypatch):
    readings = iter([60, 60, 72, 60, 61, 62])
    monkeypatch.setattr(b.time, "sleep", lambda _: None)
    monkeypatch.setattr(b, "sample", lambda _: [0., next(readings), *COOL[2:]])
    assert b.cooldown()[1] == 62
