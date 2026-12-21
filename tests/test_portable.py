"""Portable launcher, diagnostics and model-free end-to-end checks."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audiobook
import diagnostics
import profile_cli
import validate_profile
from adapter_api import CheckedAdapter
from profile_cli import load_profile


def profile_file(tmp_path):
    path = tmp_path / "a local profile.toml"
    contents = (ROOT / "profiles/adapter-example.toml").read_text()
    path.write_text(contents.replace('".venv"', '"current"'))
    return path


def cli(*args, cwd=None):
    return subprocess.run([sys.executable, str(ROOT / "audiobook.py"), *args],
                          capture_output=True, text=True, cwd=cwd)


def test_private_profile_names_and_collisions(tmp_path, monkeypatch):
    monkeypatch.setattr(profile_cli, "ROOT", tmp_path)
    monkeypatch.delenv("AUDIOSTAR_NARRATOR", raising=False)
    profiles = tmp_path / "profiles"
    private = profiles / "private" / "reader.toml"
    private.parent.mkdir(parents=True)
    private.write_text('engine = "qwen"\n[options]\nqwen_reference = "voices/private/read.wav"')
    expected = tmp_path / "voices/private/read.wav"
    assert f"--qwen-reference={expected}" in load_profile("reader").flags()
    (profiles / "local-old.toml").write_text('engine = "kokoro"')
    assert load_profile("local-old").engine == "kokoro"
    with pytest.raises(ValueError, match="not found"):
        load_profile("missing")

    other = profiles / private.name
    other.write_text('engine = "kokoro"')
    with pytest.raises(ValueError, match="ambiguous profile"):
        load_profile("reader")
    assert load_profile(str(private)).engine == "qwen"
    assert load_profile(str(other)).engine == "kokoro"


@pytest.mark.parametrize("extra", ["book.epub", "--doctor", "--validate", "--preview", "--profile=kokoro-cpu"])
def test_profile_listing_rejects_unrelated_options(extra, capsys):
    with pytest.raises(SystemExit) as exc:
        profile_cli.dispatch(["--list-profiles", extra])
    assert exc.value.code == 2
    assert "--list-profiles" in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_bulk_git_add_excludes_personal_profiles_and_audio(tmp_path):
    # Exercise the actual ignore rules in a disposable repo, never the user's index.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args):
        return subprocess.check_output(["git", "-c", "core.excludesFile=" + os.devnull, *args],
                                       cwd=tmp_path, env=env, text=True)

    git("init", "--quiet")
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    public = {f"profiles/{name}.toml" for name in profile_cli.BUILTINS}
    public.update({"voices/american-literary.wav", "samples/demo_bella.mp3"})
    personal = {"profiles/private/reader.toml", "profiles/private/notes.txt",
                "profiles/reader.toml", "profiles/local-reader.toml", "profiles/notes.txt",
                "voices/private/reader.wav", "voices/private/reader.txt", "voices/reader.txt",
                "out/audition.wav", ".cache/preview/settings.json", "samples/take.wav",
                "samples/take.mp3"}
    for name in public | personal:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    git("add", "-A")
    assert set(git("ls-files").splitlines()) == public | {".gitignore"}


def test_profiles_do_not_leak_qwen_defaults(tmp_path):
    for name in ("gtx-1080-ti", "kokoro-cpu", "qwen-auto", "adapter-example"):
        profile = load_profile(name)
        flags = profile.flags()
        assert "--library" in flags and "--sync-text" in flags and "--offline" in flags
        if profile.engine == "qwen":
            assert "--audio-checks" in flags and "--audit" not in flags
        if name == "gtx-1080-ti":
            assert "--compact-cache" in flags and "--device=cuda" in flags and "--fast" in flags
            assert "--qwen-decoder=staged" in flags and "--qwen-dtype=float32" in flags
        if profile.engine != "qwen":
            assert "--keep-cache" in flags and "--device=cpu" in flags
            assert all("qwen" not in f and f != "--fast" for f in flags)
    path = profile_file(tmp_path)
    result = cli(ROOT / "samples/book_pipeline_smoke.txt", "--profile", path,
                 "--bitrate", "128", "--preflight", "--out", tmp_path / "new out", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "new out" in result.stdout and "0.3 MiB M4B" in result.stdout
    assert not (tmp_path / "new out").exists()


@pytest.mark.parametrize("value", ['engine = "other"', 'engine = "qwen"\nenvironment = "../other"',
    'engine = "adapter"\n[options]\nrun = "command"', 'engine = "kokoro"\n[options]\naudit = "false"',
    'engine = "kokoro"\n[options]\nno_keep_cache = true'])
def test_profile_rejects_bad_settings(tmp_path, value):
    path = tmp_path / "wrong.toml"
    path.write_text(value)
    with pytest.raises(ValueError):
        load_profile(str(path))


def test_doctor_without_runtime_is_json_and_does_not_need_dependencies(tmp_path):
    path = tmp_path / "missing.toml"
    path.write_text('engine = "kokoro"\nenvironment = ".venv-does-not-exist"')
    result = subprocess.run([sys.executable, "-S", str(ROOT / "audiobook.py"), "--profile", path,
                             "--doctor", "--json"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["runtime"] is None and data["issues"] and "system" in data
    assert str(tmp_path) not in result.stdout


def test_doctor_reports_available_weights_and_failed_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    weights = tmp_path / "models--hexgrad--Kokoro-82M/snapshots/abc/model.pth"
    weights.parent.mkdir(parents=True)
    assert not diagnostics.weight_files()
    weights.touch()
    assert diagnostics.weight_files() == ["hexgrad/Kokoro-82M"]
    monkeypatch.setattr(diagnostics, "nvidia_devices", lambda: [])
    monkeypatch.setattr(diagnostics, "system_info", lambda: {})
    def failed(*a, **kw):
        raise subprocess.TimeoutExpired("probe", 1)
    monkeypatch.setattr(subprocess, "run", failed)
    data = diagnostics.inventory(Path(sys.executable))
    assert data["runtime"] is None and "failed" in data["issues"][0]


@pytest.mark.parametrize("result", [
    np.ones(50), (np.ones(10), 16000), (np.ones((2, 20)), 24000),
    (np.ones(10, dtype=int), 24000), (np.array([]), 24000),
    (np.array([np.nan]), 24000), (np.array([2.]), 24000)])
def test_adapter_enforces_audio_contract(result):
    class Broken:
        def synthesize(self, text):
            return result
    with pytest.raises(ValueError, match="adapter"):
        CheckedAdapter(Broken(), 24000).synthesize("hello")


def test_adapter_checkpoint_keys_and_lazy_loading(tmp_path, monkeypatch, capsys):
    source = tmp_path / "book.txt"
    source.write_text("Here is a story.")
    adapter = tmp_path / "adapter.py"
    adapter.write_text("raise AssertionError('imported during planning')")
    def status(*options):
        monkeypatch.setattr(sys, "argv", ["audiobook.py", str(source), "--cache-status",
                     "--engine", "adapter", "--adapter", str(adapter), "--adapter-model", "revision-1",
                     "--adapter-rate", "24000", "--device", "mps", "--out", str(tmp_path), *options])
        assert audiobook.main() == 0
        return capsys.readouterr().out.splitlines()[0]
    original = status()
    assert status("--bitrate", "128") == original
    assert status("--adapter-model", "revision-2") != original
    assert status("--device", "rocm") != original
    assert status("--style", "soft") != original
    adapter.write_text("# change\n" + adapter.read_text())
    assert status() != original


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg")
def test_full_validation_restarts_and_exports_in_isolation(tmp_path, monkeypatch, capsys):
    profile = load_profile(str(profile_file(tmp_path)))
    # Worker commands use the real checkout and interpreter. Isolate only outputs.
    monkeypatch.setattr(validate_profile, "VALIDATION_ROOT", tmp_path)
    monkeypatch.setattr(validate_profile, "inventory", lambda *a: {"runtime": {}, "system": {}, "nvidia": []})
    monkeypatch.setattr(validate_profile, "nvidia_devices", lambda: [])
    assert validate_profile.validate(profile, ["--json", "--repeat", "2"]) == 0
    data = json.loads(capsys.readouterr().out)
    run = next(tmp_path.glob("run-*"))
    assert data == json.loads((run / "report.json").read_text())
    assert data["status"] == "passed" and data["reused_first_chapter"]
    assert data["chapters"] == 4 and data["audio_seconds"] > 0
    assert str(tmp_path) not in json.dumps(data)
    assert len(list((run / "book").rglob("*.m4b"))) == 1
    assert (run / "local.log").read_text().count("Interrupted.") == 1


def test_validation_refuses_a_real_input(tmp_path):
    request = cli("--profile", profile_file(tmp_path), "--validate", "personal.epub")
    assert request.returncode == 2 and "unrecognized" in request.stderr


@pytest.mark.parametrize("platform_name,expected", [
    ("mps", "mps"), ("hip", "rocm"), ("xpu", "xpu"), ("cuda", "cuda"), ("cpu", None)])
def test_device_probe_reports_only_working_kernels(monkeypatch, platform_name, expected):
    from types import SimpleNamespace

    class Tensor:
        def __matmul__(self, other):
            return self
        def cpu(self):
            return np.array([[4.0]])

    def ones(shape, *, device, dtype):
        if dtype != "float32":
            raise RuntimeError("unsupported dtype")
        return Tensor()

    cuda = SimpleNamespace(is_available=lambda: platform_name in ("hip", "cuda"),
                           get_device_name=lambda: "GPU", mem_get_info=lambda: (2**30, 2**32),
                           get_device_properties=lambda _: SimpleNamespace(gcnArchName="example"),
                           get_device_capability=lambda: (6, 1),
                           is_bf16_supported=lambda **kw: False)
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip=platform_name == "hip", cuda=None),
                            float32="float32", float16="float16", bfloat16="bfloat16", ones=ones,
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: platform_name == "mps")),
                            xpu=SimpleNamespace(is_available=lambda: platform_name == "xpu", get_device_name=lambda: "GPU"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(diagnostics.metadata, "version", lambda _: "test")
    result = diagnostics.probe()
    assert "probe_error" not in result
    devices = result["accelerators"]
    if expected is None:
        assert not devices
    else:
        assert [x["backend"] for x in devices] == [expected]
        assert devices[0]["tested_precision"] == ["float32"]
        if expected == "cuda":
            assert devices[0]["native_bfloat16"] is False


def test_bash_forwards_profile_before_legacy_defaults(tmp_path, monkeypatch):
    path = profile_file(tmp_path)
    # No extra dependencies needed for this path. Require a real Bash bootstrap.
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(["bash", str(ROOT / "render_book.sh"), str(ROOT / "samples/book_pipeline_smoke.txt"),
                             "--profile=" + str(path), "--preflight", "--out", str(tmp_path / "output")],
                            text=True, capture_output=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "4 need synthesis" in result.stdout and "Faster-Qwen" not in result.stdout
