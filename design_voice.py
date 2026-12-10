"""Audition synthetic narrator identities with Qwen3-TTS VoiceDesign or VoxCPM2.

A designed voice may drift across independent generations. This tool makes
single-passage references; use a selected recording for future voice anchoring
rather than repeatedly designing a new narrator for each book segment.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import soundfile as sf

from engines import load_qwen_model, load_vox_model, qwen_decoder_device, qwen_precision, resolve_device
from narration import apply_pronunciations, clean_audio, load_pronunciations

VOICE_DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="short TXT passage to read")
    parser.add_argument("--engine", choices=["qwen", "vox"], default="qwen")
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=DESCRIPTION",
                        help="voice name and natural-language description; repeat to audition multiple voices")
    parser.add_argument("--out", type=Path, default=Path("out_voice_design"))
    parser.add_argument("--lang", default="English")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", "--qwen-dtype", dest="dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--qwen-decoder", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--pronunciations", type=Path, help="JSON pronunciation replacements; original transcript is preserved")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    text = args.input.read_text(encoding="utf-8-sig").strip()
    if not text or len(text) > 800:
        parser.error("use a short, nonempty passage of at most 800 characters")
    spoken = text
    if args.pronunciations:
        try:
            spoken = apply_pronunciations(text, load_pronunciations(args.pronunciations))
        except (OSError, ValueError) as exc:
            parser.error(f"invalid pronunciations file: {exc}")
    candidates = []
    for entry in args.candidate:
        name, separator, description = entry.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not description.strip():
            parser.error("each candidate must be NAME=DESCRIPTION (letters/numbers/dashes in NAME)")
        if any(old_name == name for old_name, _ in candidates):
            parser.error(f"duplicate candidate name: {name}")
        candidates.append((name, description.strip()))

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = resolve_device("qwen", args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.engine == "qwen":
        precision = qwen_precision(device, args.dtype)
        decoder = qwen_decoder_device(device, precision, args.qwen_decoder)
        print(f"Loading Qwen VoiceDesign on {device} ({precision}, decoder={decoder})...", flush=True)
        model = load_qwen_model(VOICE_DESIGN_MODEL, device, precision, decoder)
    else:
        if args.qwen_decoder != "auto":
            parser.error("--qwen-decoder applies only to Qwen")
        model = load_vox_model(device, args.dtype)
    for name, description in candidates:
        print(f"Designing {name}: {description}", flush=True)
        if args.engine == "qwen":
            wavs, rate = model.generate_voice_design(text=spoken, language=args.lang, instruct=description)
            if len(wavs) != 1:
                raise RuntimeError("VoiceDesign returned an unexpected number of recordings")
            audio = clean_audio(wavs[0], rate)
        else:
            # Vox's documented parenthesized voice description is model
            # conditioning, not part of the narrated source text.
            waveform = model.generate(text=f"({description}){spoken}", cfg_value=2.0,
                                      inference_timesteps=10, max_len=1024)
            rate = model.tts_model.sample_rate
            audio = clean_audio(waveform, rate)
        path = args.out / f"{name}.wav"
        tmp = path.with_suffix(".partial.wav")
        sf.write(tmp, audio, rate, subtype="PCM_16")
        tmp.replace(path)
        path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
        if spoken != text:
            path.with_suffix(".spoken.txt").write_text(spoken + "\n", encoding="utf-8")
        path.with_suffix(".style.txt").write_text(description + "\n", encoding="utf-8")
        print(f"  {path}: {len(audio)/rate:.1f} seconds", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
