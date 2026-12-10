"""Qwen style and precision routing tests without loading model weights."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from engines import QWEN_STYLE, QwenEngine, qwen_precision


@pytest.mark.parametrize("capability,free,expected", [
    ((6, 1), 9, "float16"),
    ((6, 1), 20, "float32"),
    ((8, 6), 8, "bfloat16"),
])
def test_qwen_auto_precision(monkeypatch, capability, free, expected):
    cuda = SimpleNamespace(get_device_capability=lambda: capability,
                           mem_get_info=lambda: (free * 1024**3, 24 * 1024**3))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert qwen_precision("cuda", "auto") == expected


def test_qwen_cpu_precision():
    assert qwen_precision("cpu", "auto") == "float32"
    assert qwen_precision("cuda", "float32") == "float32"


def test_qwen_synthesis_passes_style_separately_from_text():
    calls = []
    engine = object.__new__(QwenEngine)
    engine.model = SimpleNamespace(generate_custom_voice=lambda **kwargs: (
        calls.append(kwargs) or [np.array([.1, .2], dtype=np.float32)], 24000))
    engine.voice, engine.language, engine.speed, engine.style = "Ryan", "English", 1.0, QWEN_STYLE
    engine.reference_prompt = None
    result = engine.synthesize("Hello!")
    np.testing.assert_allclose(result, [.1, .2])
    assert calls == [{"text": "Hello!", "language": "English", "speaker": "Ryan", "instruct": QWEN_STYLE}]


def test_qwen_decoder_offload():
    from engines import qwen_decoder_device
    assert qwen_decoder_device("cuda", "float32", "auto") == "cpu"
    assert qwen_decoder_device("cuda", "float16", "auto") == "cuda"
    assert qwen_decoder_device("cuda", "float16", "cpu") == "cpu"
    assert qwen_decoder_device("cuda", "float32", "cuda") == "cuda"
    assert qwen_decoder_device("cpu", "float32", "auto") == "cpu"
    with pytest.raises(ValueError):
        qwen_decoder_device("cpu", "float32", "cuda")


def test_qwen_reference_uses_cached_prompt():
    calls = []
    engine = object.__new__(QwenEngine)
    engine.model = SimpleNamespace(generate_voice_clone=lambda **kwargs: (
        calls.append(kwargs) or [np.array([.1, .2], dtype=np.float32)], 24000))
    engine.language, engine.speed, engine.reference_prompt = "English", 1, "prompt"
    engine.text_mode = "full"
    np.testing.assert_allclose(engine.synthesize("A new passage."), [.1, .2])
    assert calls == [{"text": "A new passage.", "language": "English",
                      "voice_clone_prompt": "prompt", "non_streaming_mode": True}]


def test_vox_uses_reference_and_style():
    from engines import VoxEngine, engine_sample_rate
    calls = []
    engine = object.__new__(VoxEngine)
    engine.model = SimpleNamespace(generate=lambda **kwargs: calls.append(kwargs) or np.array([.1, .2]))
    engine.reference, engine.speed, engine.style = "narrator.wav", 1, "Warm"
    engine.reference_text = None
    np.testing.assert_allclose(engine.synthesize("A new passage."), [.1, .2])
    assert calls[0]["text"] == "(Warm)A new passage."
    assert calls[0]["reference_wav_path"] == "narrator.wav"
    assert engine_sample_rate("vox") == 48000
    assert engine_sample_rate("qwen") == 24000


def test_vox_continuation_uses_exact_reference_transcript():
    from engines import VoxEngine
    calls = []
    engine = object.__new__(VoxEngine)
    engine.model = SimpleNamespace(generate=lambda **kwargs: calls.append(kwargs) or np.array([.1, .2]))
    engine.reference, engine.speed, engine.style = "narrator.wav", 1, None
    engine.reference_text = "A reference sentence."
    engine.synthesize("A new passage.")
    assert calls[0]["text"] == "A new passage."
    assert calls[0]["prompt_wav_path"] == "narrator.wav"
    assert calls[0]["prompt_text"] == "A reference sentence."
    assert "reference_wav_path" not in calls[0]


def test_qwen_reference_incremental_mode():
    calls = []
    engine = object.__new__(QwenEngine)
    engine.model = SimpleNamespace(generate_voice_clone=lambda **kwargs: (
        calls.append(kwargs) or [np.array([.1, .2], dtype=np.float32)], 24000))
    engine.language, engine.speed, engine.reference_prompt = "English", 1, "prompt"
    engine.text_mode = "streaming"
    engine.synthesize("A complete sentence.")
    assert calls[0]["non_streaming_mode"] is False


def test_tempo_uses_artifact_free_comparison_method():
    from engines import tempo_filter
    assert tempo_filter(.85) == "atempo=0.85"


def test_comparison_external_gguf_preserves_symlink_extension(monkeypatch, tmp_path):
    import compare_models
    import soundfile as sf
    binary = tmp_path / "audiocpp_cli"
    binary.touch()
    blob = tmp_path / "abc123"
    blob.write_bytes(b"model")
    model = tmp_path / "fish.gguf"
    model.symlink_to(blob)
    reference = tmp_path / "ref.wav"
    sf.write(reference, np.full(2400, .2, dtype=np.float32), 24000)
    reference.with_suffix(".txt").write_text("A reference voice.")
    source = tmp_path / "prose.txt"
    source.write_text("A complete sentence.")
    output = tmp_path / "out"
    calls = []
    monkeypatch.setattr(compare_models.subprocess, "check_output", lambda *a, **kw: "audio.cpp test")
    def run(cmd, check):
        calls.append(cmd)
        raw = cmd[cmd.index("--out") + 1]
        sf.write(raw, np.full(2400, .2, dtype=np.float32), 24000)
    monkeypatch.setattr(compare_models.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", [
        "compare_models.py", str(source), "--engine", "fish", "--reference", str(reference),
        "--model", str(model), "--audiocpp", str(binary), "--out", str(output)])
    assert compare_models.main() == 0
    assert calls[0][calls[0].index("--model") + 1].endswith("fish.gguf")
    assert calls[0][calls[0].index("--reference-text") + 1] == "A reference voice."
    assert (output / "fish-prose.wav").is_file()
    assert (output / "fish-prose.json").is_file()


def test_fish_engine_native_rate_reference_and_style(monkeypatch, tmp_path):
    import engines
    import soundfile as sf
    calls = []
    ref = tmp_path / "ref.wav"
    ref.touch()
    def run(cmd, check):
        calls.append(cmd)
        sf.write(cmd[cmd.index("--out") + 1], np.full(4410, .2, dtype=np.float32), 44100)
    monkeypatch.setattr(engines.subprocess, "run", run)
    engine = engines.FishEngine("audiocpp_cli", "model.gguf", str(ref), "Reference text.",
                                1.0, "vulkan", "Warm narration", seed=17)
    result = engine.synthesize("A new passage.")
    assert len(result) == 4410
    assert calls[0][calls[0].index("--text") + 1] == "[Warm narration] A new passage."
    assert calls[0][calls[0].index("--reference-text") + 1] == "Reference text."
    assert calls[0][calls[0].index("--seed") + 1] == "17"
    assert engines.engine_sample_rate("fish") == 44100


def test_fish_runtime_detects_cached_gguf_without_resolving_extension(monkeypatch, tmp_path):
    import engines
    exe = tmp_path / "audiocpp_cli"
    exe.touch()
    exe.chmod(0o755)
    hub = tmp_path / "hf"
    model = hub / "models--audio-cpp--audio.cpp-gguf" / "snapshots" / "revision" / engines.FISH_GGUF_FILE
    model.parent.mkdir(parents=True)
    blob = tmp_path / "blob"
    blob.write_bytes(b"weights")
    model.symlink_to(blob)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    binary, path = engines.find_fish_runtime(exe, None)
    assert binary == str(exe)
    assert path == str(model)
    assert path.endswith(".gguf")
