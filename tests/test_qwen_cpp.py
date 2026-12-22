"""Model-free coverage of the offline Linux audio.cpp profile and lifecycle."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import soundfile as sf

import audiobook
import environments
import profile_cli
import qwen_cpp
from cli_options import render_parser

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux server lifecycle")


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.delenv("AUDIOSTAR_NARRATOR", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model = tmp_path / "test model.gguf"
    model.write_bytes(b"GGUF test model")
    monkeypatch.setattr(qwen_cpp, "MODEL_SHA256", hashlib.sha256(model.read_bytes()).hexdigest())
    exe = tmp_path / "server"
    exe.write_text(f"#!{sys.executable}\n" + r'''
import http.server, io, json, os, pathlib, socketserver, sys, time, wave
if "--version" in sys.argv:
    print("audio.cpp 0.9.8\nbackends: cpu,vulkan")
    sys.exit()
assert "--no-ui" in sys.argv and "--parallel-jobs" not in sys.argv
assert sys.argv[sys.argv.index("--backend")+1] == "vulkan"
assert sys.argv[sys.argv.index("--model")+1].endswith(".gguf")
assert os.environ["OMP_NUM_THREADS"] == "1"
path = sys.argv[sys.argv.index("--host")+1]
assert path.startswith("unix:")
log = pathlib.Path(__file__).with_name("calls")
timeout_marker = log.with_name("timeout")
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        assert self.path == "/health"
        self.send_response(200)
        self.end_headers()
    def do_POST(self):
        assert self.path == "/v1/audio/speech"
        body=json.loads(self.rfile.read(int(self.headers["content-length"])))
        with log.open("a") as stream:
            print(json.dumps([os.getpid(),path,body]), file=stream)
        if body["input"].endswith(os.getenv("FAIL_ON", "never-fail")):
            self.send_error(500, "private text")
            return
        timeout = os.getenv("TIMEOUT_ON")
        if (timeout == "always" or (timeout == "once" and not timeout_marker.exists())
                or (timeout == "long" and len(body["input"]) > 170)):
            timeout_marker.touch()
            time.sleep(30)
            return
        buf=io.BytesIO()
        with wave.open(buf,"wb") as wav:
            wav.setparams((1,2,24000,0,"NONE",""))
            wav.writeframes(b"\x00\x20\x00\xe0"*48000)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(buf.getvalue())
with socketserver.UnixStreamServer(path[5:], Handler) as server:
    server.serve_forever()
''')
    exe.chmod(0o700)
    p = profile_cli.load_profile("audio-cpp")
    assert p.engine == "qwen-cpp"
    p.options.update(qwen_gguf=str(model), audiocpp_server=str(exe))
    return p


def test_identity_and_pin(local, tmp_path, monkeypatch):
    args = render_parser().parse_args(local.flags())
    assert args.audio_checks and args.offline and args.sync_text and args.keep_cache
    assert args.device == "vulkan" and args.chunk_chars == 450
    assert not args.fast and not args.audit
    assert "--audit" in environments.whisper_flags(local.flags())
    monkeypatch.setattr(environments, "load_profile", lambda _: local)
    monkeypatch.setattr(profile_cli, "interpreter", lambda _: Path(sys.executable))
    pin = environments.snapshot("audio-cpp")
    assert environments.check(pin)[1] == pin["flags"]
    assert pin["dependencies"]["audio_cpp"] == qwen_cpp.resolve(args).identity()
    (tmp_path / "libggml-vulkan.so").write_bytes(b"change")
    with pytest.raises(ValueError, match="changed"):
        environments.check(pin)
    args.qwen_gguf.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        qwen_cpp.resolve(args)
    assert not (tmp_path / "calls").exists()


def test_hub_link_keeps_extension(local, tmp_path, monkeypatch):
    args = render_parser().parse_args(local.flags())
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    path = tmp_path / "models--audio-cpp--audio.cpp-gguf/snapshots" / qwen_cpp.REVISION / qwen_cpp.GGUF
    args.qwen_gguf = None
    with pytest.raises(ValueError, match="Missing Qwen"):
        qwen_cpp.paths(args)
    path.parent.mkdir(parents=True)
    blob = tmp_path / "blob"
    blob.write_bytes(b"GGUF test model")
    path.symlink_to(blob)
    assert qwen_cpp.resolve(args).model == path
    args.audiocpp_server.unlink()
    with pytest.raises(ValueError, match="executable"):
        qwen_cpp.paths(args)


@pytest.mark.parametrize("mode", ["once", "always"])
def test_speech_timeout_restarts_server_once(local, tmp_path, monkeypatch, capsys, mode):
    monkeypatch.setenv("TIMEOUT_ON", mode)
    monkeypatch.setattr(qwen_cpp, "SPEECH_TIMEOUT_SECONDS", .5)
    args = render_parser().parse_args(local.flags())
    engine = qwen_cpp.QwenCpp(qwen_cpp.resolve(args), args.qwen_reference, "Reference.")
    try:
        if mode == "always":
            with pytest.raises(TimeoutError, match="timed out again after one retry"):
                engine.synthesize("Unique passage.")
        else:
            assert len(engine.synthesize("Unique passage.")) == 96000
    finally:
        engine.close()
    first, second = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    assert first[:2] != second[:2]
    assert first[2] == second[2]
    assert all(not Path(call[1][5:]).exists() for call in (first, second))
    assert capsys.readouterr().out.count("retrying this passage once") == 1


def test_repeated_timeout_splits_only_the_stalled_passage(local, tmp_path, monkeypatch):
    monkeypatch.setenv("TIMEOUT_ON", "long")
    monkeypatch.setattr(qwen_cpp, "SPEECH_TIMEOUT_SECONDS", .5)
    args = render_parser().parse_args(local.flags())
    engine = qwen_cpp.QwenCpp(qwen_cpp.resolve(args), args.qwen_reference, "Reference.")
    first = "The wave rose over the anchored boat and carried it past the dock into the open sea."
    second = "On the shore, everyone could see the last light reflecting off the water as evening fell."
    text = f"{first} {second}"
    assert len(text) > 170
    try:
        audio = engine.synthesize(text)
        assert len(audio) == 2 * 96000 + round(.15 * qwen_cpp.RATE)
        engine.synthesize("Next passage.")
    finally:
        engine.close()
    calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    assert [body["input"] for _, _, body in calls] == [text, text, first, second, "Next passage."]
    assert len({address for _, address, _ in calls}) == 3
    assert calls[2][:2] == calls[3][:2] == calls[4][:2]
    assert all(not Path(address[5:]).exists() for _, address, _ in calls)


@pytest.mark.parametrize("extra", [
    ["--fast"], ["--speed", "1.1"], ["--device", "cuda"], ["--lang", "de"],
    ["--qwen-decoder", "staged"], ["--qwen-size", "0.6b"], ["--voice", "Ryan"],
    ["--chunk-chars", "451"], ["--qwen-base-text-mode", "streaming"]])
def test_reject_incompatible_options(local, monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["audiobook.py", *local.flags(), *extra, "--preflight", "samples/demo.txt"])
    with pytest.raises(SystemExit) as exc:
        audiobook.main()
    assert exc.value.code == 2


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs FFmpeg")
def test_persistent_server_and_retry(local, tmp_path, monkeypatch, capsys):
    book = tmp_path / "Sample.txt"
    book.write_text("Chapter 1\n\nFirst sentence.\n\nChapter 2\n\nSecond sentence.\n\nChapter 3\n\nLast sentence.")
    out, cache, log = (tmp_path / p for p in ("output", "cache", "calls"))

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["audiobook.py", *local.flags(), "--out", str(out),
                                          "--cache-dir", str(cache), *options, str(book)])
        return audiobook.main()

    assert run("--preflight") == 0
    assert not log.exists()
    monkeypatch.setenv("FAIL_ON", "Second sentence.")
    assert run() == 1
    error = capsys.readouterr().err
    assert "HTTP 500" in error and "private text" not in error
    first = next(cache.rglob("0001_*.wav"))
    stamp = first.stat().st_mtime_ns
    assert all(p.name.endswith(".partial.wav") for p in cache.rglob("0002_*.wav"))
    assert not list(out.rglob("*.m4b"))
    monkeypatch.delenv("FAIL_ON")
    assert run() == 0
    assert first.stat().st_mtime_ns == stamp
    assert run("--cached-only") == 0
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [body["input"].splitlines()[-1] for _, _, body in calls] == [
        "First sentence.", "Second sentence.", "Second sentence.", "Last sentence."]
    assert calls[0][:2] == calls[1][:2] and calls[2][:2] == calls[3][:2]
    assert calls[1][1] != calls[2][1]
    for pid, address, body in calls:
        assert not Path(address[5:]).exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert body["options"] == {"language": "en", "seed": 342, "x_vector_only_mode": False}
        assert body["reference_text"] == Path(body["voice_ref"]).with_suffix(".txt").read_text().strip()
    assert next(out.rglob("*.m4b.vtt")).is_file()
    assert next(out.rglob("*.checks.json")).is_file()
    receipt = environments.read(next(cache.rglob("runtime.json")))
    assert receipt["synthesis"]["audio_cpp"]["model_sha256"] == qwen_cpp.MODEL_SHA256


@pytest.mark.parametrize("rate,channels,cut", [(24000, 1, 200), (16000, 1, 0), (24000, 2, 0)])
def test_bad_response_not_checkpointed(local, monkeypatch, rate, channels, cut):
    args = render_parser().parse_args(local.flags())
    engine = qwen_cpp.QwenCpp(qwen_cpp.resolve(args), args.qwen_reference, "Reference.")
    wav = io.BytesIO()
    sf.write(wav, np.zeros((24000, channels)), rate, format="WAV")
    body = wav.getvalue()
    monkeypatch.setattr(qwen_cpp, "request", lambda *a: body[:len(body)-cut])
    monkeypatch.setattr(engine, "start", lambda: None)
    engine.socket = None
    with pytest.raises(ValueError, match="WAV"):
        engine.synthesize("A new sentence.")
