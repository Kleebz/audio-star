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
import time
from pathlib import Path

import soundfile as sf

from engines import (
    QWEN_BASE_MODEL, QWEN_SMALL_MODEL, VOX_MODEL, engine_sample_rate, load_engine, qwen_decoder_device,
    qwen_precision, resolve_device, vox_precision,
)
from narration import clean_audio

EXTERNAL_FAMILIES = {"gguf": "qwen3_tts", "fish": "fish_audio", "higgs": "higgs_audio_tts"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--engine", required=True, choices=["qwen", "vox", *EXTERNAL_FAMILIES])
    ap.add_argument("--reference", type=Path, required=True,
                    help="same synthetic/consented reference WAV for all models")
    ap.add_argument("--reference-text", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out_model_comparison"))
    ap.add_argument("--seed", type=int, default=342)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    ap.add_argument("--qwen-decoder", choices=["auto", "cpu", "cuda", "staged"], default="auto")
    ap.add_argument("--fast", action="store_true", help="use Faster-Qwen in staged mode")
    ap.add_argument("--qwen-size", choices=["1.7b", "0.6b"], default="1.7b")
    ap.add_argument("--threads", type=int, default=8, help="audio.cpp threads")
    ap.add_argument("--audiocpp", type=Path, help="audio.cpp executable for audio.cpp engines")
    ap.add_argument("--model", type=Path, help="GGUF model file for audio.cpp engines")
    ap.add_argument("--backend", choices=["vulkan", "cpu", "cuda"], default="vulkan")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    staged = args.qwen_decoder == "staged"
    if (staged or args.fast or args.qwen_size == "0.6b") and args.engine != "qwen":
        ap.error("staged decoding and Qwen options require --engine qwen")
    if args.fast and (not staged or args.dtype != "float32"):
        ap.error("--fast requires --qwen-decoder staged --dtype float32")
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

    started = time.perf_counter()
    external = args.engine in EXTERNAL_FAMILIES
    if external:
        if not args.audiocpp or not args.audiocpp.is_file() or not args.model or not args.model.is_file():
            ap.error("audio.cpp engines require --audiocpp and --model pointing to local files")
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
            model_label = QWEN_SMALL_MODEL if args.qwen_size == "0.6b" else QWEN_BASE_MODEL
            engine = load_engine("qwen", args.reference.stem, "English", 1.0,
                                 device, None, precision, "cpu" if staged else decoder, str(args.reference),
                                 transcript, "streaming", base_model=model_label)
            if args.fast:
                from qwen_fast import GraphTalker
                engine = GraphTalker(engine)
        else:
            precision = vox_precision(device, args.dtype)
            decoder = "runtime-managed"
            model_label = VOX_MODEL
            engine = load_engine("vox", str(args.reference), "auto", 1.0,
                                 device, None, precision, reference_text=transcript)
        runtime = f"torch {torch.__version__}"
    load_seconds = time.perf_counter() - started
    token_times = []
    tokens = []
    if staged:
        from qwen_staged import QwenGpuDecoder, generate_tokens, release_cuda
        for path, text in texts:
            print(f"Generating speech tokens for {path}...", flush=True)
            torch.manual_seed(args.seed)
            before = time.perf_counter()
            tokens.append(generate_tokens(engine, text))
            token_times.append(time.perf_counter() - before)
        del engine
        release_cuda()
        before = time.perf_counter()
        engine = QwenGpuDecoder(model_label, precision, 1.)
        load_seconds += time.perf_counter() - before
    ref_hash = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    profile = args.engine
    if args.engine == "qwen" and (staged or args.qwen_size != "1.7b"):
        profile += f"-{args.qwen_size}-{'fast' if args.fast else decoder}"
    for index, (path, text) in enumerate(texts):
        label = f"{profile}-{path.stem}"
        target = args.out / f"{label}.wav"
        print(f"Rendering {label} using {model_label}...", flush=True)
        before = time.perf_counter()
        if external:
            with tempfile.TemporaryDirectory() as tmp:
                raw = Path(tmp) / "raw.wav"
                cmd = [exe, "--task", "clon", "--family", EXTERNAL_FAMILIES[args.engine],
                       "--model", model_label, "--backend", device, "--threads", str(args.threads),
                       "--text", text, "--voice-ref", str(args.reference.resolve()),
                       "--reference-text", transcript, "--seed", str(args.seed),
                       "--out", str(raw), "--metrics"]
                if args.engine == "fish":
                    cmd += ["--session-option", "fish_audio.codec_window_frames=32"]
                elif args.engine == "gguf":
                    cmd += ["--language", "en"]
                else:
                    cmd += ["--session-option", "higgs_audio_tts.attention=eager"]
                subprocess.run(cmd, check=True)
                waveform, rate = sf.read(raw, dtype="float32")
        elif staged:
            waveform, rate = engine.decode(tokens[index]), engine_sample_rate("qwen")
        else:
            torch.manual_seed(args.seed)
            waveform, rate = engine.synthesize(text), engine_sample_rate(args.engine)
        elapsed = time.perf_counter() - before
        seconds = elapsed + (token_times[index] if staged else 0.)
        audio = clean_audio(waveform, rate)
        sf.write(target, audio, rate, subtype="PCM_16")
        metadata = {
            "setup_seconds_per_run": load_seconds, "synthesis_seconds": seconds,
            "realtime_factor": len(audio) / rate / seconds, "fast": args.fast,
            "token_seconds": token_times[index] if staged else None,
            "decode_seconds": elapsed if staged else None,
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
