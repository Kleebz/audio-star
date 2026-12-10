"""Voice audition commands save reusable reference audio and transcripts."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent))
import design_voice


def test_voice_design_writes_reference_and_exact_text(monkeypatch, tmp_path):
    source = tmp_path / "passage.txt"
    source.write_text("A short sample of the narrator.", encoding="utf-8")
    output = tmp_path / "output"
    calls = []
    model = SimpleNamespace(generate_voice_design=lambda **kwargs: (
        calls.append(kwargs) or [np.full(2400, .2, dtype=np.float32)], 24000))
    monkeypatch.setattr(design_voice, "load_qwen_model", lambda *args: model)
    monkeypatch.setattr(design_voice, "resolve_device", lambda *args: "cpu")
    monkeypatch.setattr(sys, "argv", [
        "design_voice.py", str(source), "--candidate", "warm=Warm, mature voice",
        "--out", str(output), "--device", "cpu"])
    assert design_voice.main() == 0
    assert calls == [{"text": source.read_text(), "language": "English",
                      "instruct": "Warm, mature voice"}]
    assert sf.info(output / "warm.wav").samplerate == 24000
    assert (output / "warm.txt").read_text().strip() == source.read_text()
    assert (output / "warm.style.txt").read_text().strip() == "Warm, mature voice"


def test_vox_design_preserves_native_sample_rate(monkeypatch, tmp_path):
    source = tmp_path / "passage.txt"
    source.write_text("A short sample.", encoding="utf-8")
    output = tmp_path / "output"
    calls = []
    model = SimpleNamespace(
        generate=lambda **kwargs: calls.append(kwargs) or np.full(4800, .2, dtype=np.float32),
        tts_model=SimpleNamespace(sample_rate=48000))
    monkeypatch.setattr(design_voice, "load_vox_model", lambda *args: model)
    monkeypatch.setattr(design_voice, "resolve_device", lambda *args: "cpu")
    monkeypatch.setattr(sys, "argv", [
        "design_voice.py", str(source), "--engine", "vox", "--candidate", "warm=Warm voice",
        "--out", str(output), "--device", "cpu"])
    assert design_voice.main() == 0
    assert calls[0]["text"] == "(Warm voice)A short sample."
    assert sf.info(output / "warm.wav").samplerate == 48000


def test_voice_design_pronunciation_keeps_source_transcript(monkeypatch, tmp_path):
    source = tmp_path / "passage.txt"
    source.write_text("A Genevese narrator.", encoding="utf-8")
    replacements = tmp_path / "pronunciations.json"
    replacements.write_text('{"Genevese": "Jen-uh-veez"}', encoding="utf-8")
    calls = []
    model = SimpleNamespace(generate_voice_design=lambda **kwargs: (
        calls.append(kwargs) or [np.full(2400, .2, dtype=np.float32)], 24000))
    monkeypatch.setattr(design_voice, "load_qwen_model", lambda *args: model)
    monkeypatch.setattr(design_voice, "resolve_device", lambda *args: "cpu")
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "design_voice.py", str(source), "--candidate", "voice=Warm narrator",
        "--pronunciations", str(replacements), "--out", str(output), "--device", "cpu"])
    assert design_voice.main() == 0
    assert calls[0]["text"] == "A Jen-uh-veez narrator."
    assert (output / "voice.txt").read_text().strip() == source.read_text()
    assert (output / "voice.spoken.txt").read_text().strip() == "A Jen-uh-veez narrator."
