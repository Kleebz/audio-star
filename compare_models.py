"""Render a repeatable, reference-controlled listening test of local TTS models.

Each input is read verbatim, in a single request for short comparison passages.
No speed changes or pronunciation overrides are applied: this exposes the native
model's delivery and pronunciation. WAVs and per-take metadata are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from engines import (
    QWEN_BASE_MODEL, VOX_MODEL, engine_sample_rate, load_engine, qwen_decoder_device,
    qwen_precision, resolve_device, vox_precision,
)
from narration import clean_audio

EXTERNAL_FAMILIES = {"fish": "fish_audio", "higgs": "higgs_audio_tts"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--engine", required=True, choices=["qwen", "vox", "fish", "higgs"])
    ap.add_argument("--reference", type=Path, required=True,
                    help="same synthetic/consented reference WAV for all models")
    ap.add_argument("--reference-text", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out_model_comparison"))
    ap.add_argument("--seed", type=int, default=342)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    ap.add_argument("--qwen-decoder", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--audiocpp", type=Path, help="audio.cpp executable for Fish/Higgs")
    ap.add_argument("--model", type=Path, help="GGUF model file for Fish/Higgs")
    ap.add_argument("--backend", choices=["vulkan", "cpu", "cuda"], default="vulkan")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    if not args.reference.is_file():
        ap.error("reference WAV does not exist")
    transcript_path = args.reference_text or args.reference.with_suffix(".txt")
    transcript = transcript_path.read_text(encoding="utf-8-sig").strip()
    if not transcript:
        ap.error("reference transcript is empty")
    if args.seed < 0:
        ap.error("--seed must be nonnegative")
    texts = []
    for path in args.inputs:
        text = path.read_text(encoding="utf-8-sig").strip()
        if not text or len(text) > 800:
            ap.error(f"comparison passage must contain 1-800 characters: {path}")
        texts.append((path, text))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args.out.mkdir(parents=True, exist_ok=True)

    external = args.engine in EXTERNAL_FAMILIES
    if external:
        if not args.audiocpp or not args.audiocpp.is_file() or not args.model or not args.model.is_file():
            ap.error("Fish/Higgs require --audiocpp and --model pointing to local files")
        exe = str(args.audiocpp.resolve())
        model_label = os.path.abspath(args.model)
        runtime = subprocess.check_output([exe, "--version"], text=True).strip()
        precision = "GGUF (see model filename)"
        device = args.backend
        decoder = "runtime-managed"
    else:
        import torch
        device = resolve_device(args.engine, args.device)
        if args.engine == "qwen":
            precision = qwen_precision(device, args.dtype)
            decoder = qwen_decoder_device(device, precision, args.qwen_decoder)
            model_label = QWEN_BASE_MODEL
            engine = load_engine("qwen", args.reference.stem, "English", 1.0,
                                 device, None, precision, decoder, str(args.reference),
                                 transcript, "streaming")
        else:
            precision = vox_precision(device, args.dtype)
            decoder = "runtime-managed"
            model_label = VOX_MODEL
            engine = load_engine("vox", str(args.reference), "auto", 1.0,
                                 device, None, precision)
        runtime = f"torch {torch.__version__}"
    ref_hash = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    for path, text in texts:
        label = f"{args.engine}-{path.stem}"
        target = args.out / f"{label}.wav"
        print(f"Rendering {label} using {model_label}...", flush=True)
        if external:
            with tempfile.TemporaryDirectory() as tmp:
                raw = Path(tmp) / "raw.wav"
                cmd = [exe, "--task", "clon", "--family", EXTERNAL_FAMILIES[args.engine],
                       "--model", model_label, "--backend", device, "--threads", "8",
                       "--text", text, "--voice-ref", str(args.reference.resolve()),
                       "--reference-text", transcript, "--seed", str(args.seed),
                       "--out", str(raw), "--metrics"]
                if args.engine == "fish":
                    cmd += ["--session-option", "fish_audio.codec_window_frames=32"]
                else:
                    cmd += ["--session-option", "higgs_audio_tts.attention=eager"]
                subprocess.run(cmd, check=True)
                waveform, rate = sf.read(raw, dtype="float32")
        else:
            torch.manual_seed(args.seed)
            waveform, rate = engine.synthesize(text), engine_sample_rate(args.engine)
        audio = clean_audio(waveform, rate)
        sf.write(target, audio, rate, subtype="PCM_16")
        metadata = {
            "engine": args.engine, "model": model_label, "runtime": runtime,
            "device": device, "precision": precision, "decoder": decoder,
            "reference_sha256": ref_hash, "reference_text": transcript,
            "source": str(path), "text": text, "seed": args.seed, "sample_rate": rate,
            "duration": len(audio) / rate, "words_per_minute": len(text.split()) * 60 * rate / len(audio),
        }
        target.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"  {target}: {metadata['duration']:.2f}s, {metadata['words_per_minute']:.0f} WPM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
