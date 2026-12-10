"""Local, post-render speech-to-text audit of audiobook segments.

This detects likely omissions, repetitions, and wrong words, not phonetic
pronunciation or acting quality. It never overwrites generated audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from math import gcd
from pathlib import Path
from importlib.metadata import version


_SPELLINGS = {"honour": "honor", "honours": "honors", "colour": "color",
              "colours": "colors", "favour": "favor", "favours": "favors",
              "counsellor": "counselor", "counsellors": "counselors",
              "centre": "center", "theatre": "theater", "neighbour": "neighbor",
              "endeavour": "endeavor", "endeavours": "endeavors"}
_NUMBERS = dict(zip(map(str, range(11)),
                    "zero one two three four five six seven eight nine ten".split()))


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return [_SPELLINGS.get(word, _NUMBERS.get(word, word))
            for word in re.findall(r"\b\w+(?:'\w+)*\b", text)]


def compare_text(expected: str, heard: str) -> dict:
    """Flag substantial differences without treating isolated ASR errors as proof."""
    source, recognition = words(expected), words(heard)
    differences = []
    for kind, a, b, c, d in SequenceMatcher(None, source, recognition, autojunk=False).get_opcodes():
        if kind != "equal":
            differences.append({"type": kind, "expected": " ".join(source[a:b]),
                                "heard": " ".join(recognition[c:d]),
                                "count": max(b - a, d - c)})
    edits = sum(diff["count"] for diff in differences)
    rate = edits / max(1, len(source))
    missing_or_extra = any(diff["type"] in ("insert", "delete") and diff["count"] >= 3
                           for diff in differences)
    status = ("review" if (source and not recognition) or missing_or_extra or (edits >= 3 and rate >= .12)
              else "minor" if edits else "pass")
    return {"status": status, "expected_words": len(source), "recognized_words": len(recognition),
            "estimated_word_difference_rate": round(rate, 4), "differences": differences}


def load_audio(path: Path):
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    divisor = gcd(rate, 16000)
    return resample_poly(audio, 16000 // divisor, rate // divisor) if rate != 16000 else audio


def cached_transcription(path: Path, transcribe, cache: Path | None, model_key: str) -> str:
    """Store one transcript per exact audio/model combination for resumable audits."""
    if cache is None:
        return transcribe(path)
    with path.open("rb") as handle:
        audio_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    key = hashlib.sha256(f"{model_key}:{audio_hash}".encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{key}.json"
    try:
        result = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(result, str):
            return result
    except (OSError, ValueError):
        pass
    heard = transcribe(path)
    temporary = target.with_suffix(".partial.json")
    temporary.write_text(json.dumps(heard, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)
    return heard


def audit(entries: list[dict], transcribe, on_progress=lambda done, total, status: None,
          cache: Path | None = None, model_key: str = "default") -> dict:
    results = []
    for index, entry in enumerate(entries, 1):
        heard = cached_transcription(Path(entry["audio"]), transcribe, cache, model_key)
        result = {**entry, "heard": heard, **compare_text(entry["expected"], heard)}
        # Scratch-cache paths will disappear after successful encoding; retain
        # chapter-relative timestamps for finding the affected final audio.
        result.pop("audio")
        results.append(result)
        on_progress(index, len(entries), result["status"])
    counts = Counter(result["status"] for result in results)
    return {"summary": {status: counts[status] for status in ("pass", "minor", "review")},
            "segments": results, "limitations": "ASR is imperfect. Matching words do not prove correct pronunciation, and differences may be ASR errors. No audio is changed."}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--cache", type=Path, help="directory for resumable transcription checkpoints")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    from faster_whisper import WhisperModel

    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not entries:
        ap.error("manifest contains no audio segments")
    model = None

    def transcribe(path):
        nonlocal model
        if model is None:
            print(f"\n  Loading local {args.model} speech verifier on CPU...", flush=True)
            model = WhisperModel(args.model, device="cpu", compute_type="int8",
                                 cpu_threads=min(8, os.cpu_count() or 1), local_files_only=args.offline)
        segments, _ = model.transcribe(load_audio(path), beam_size=3,
                                       condition_on_previous_text=False)
        return " ".join(segment.text.strip() for segment in segments)

    report = audit(entries, transcribe, lambda done, total, status:
                   print(f"\r  Verified {done}/{total} ({status})        ", end="", flush=True),
                   cache=args.cache, model_key=f"{args.model}:faster-whisper-{version('faster-whisper')}:v1")
    report["model"] = args.model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial.json")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.out)
    print(f"\n  Audit: {report['summary']} | {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
