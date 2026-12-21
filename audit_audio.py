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
import signal
import subprocess
import sys
import sysconfig
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from math import gcd
from pathlib import Path
from importlib.metadata import version
from statistics import median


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


def repeated_audio(audio) -> dict | None:
    """Find a near-duplicate two-second speech envelope in a 16 kHz segment.

    A replay may disappear from Whisper's transcript. Compare energy and
    high-frequency changes, independently of the words. Bound the search
    to short segments so a legacy chapter WAV cannot cause quadratic work.
    """
    import numpy as np

    if not 4 * 16000 <= len(audio) <= 90 * 16000:
        return None
    # 10 ms frames, smoothed over 40 ms for sub-frame alignment.
    frames = audio[:len(audio) // 160 * 160].reshape(-1, 160)
    power = np.stack([(frames ** 2).mean(axis=1),
                      (np.diff(frames, axis=1) ** 2).mean(axis=1)], axis=1)
    power = sum(power[i:i + len(frames) - 3] for i in range(4)) / 4
    peak = power[:, 0].max()
    if peak < 1e-6:
        return None
    features = np.log(np.maximum(power, power.max(axis=0) * 1e-4 + 1e-12))
    size = 200  # 2 seconds at 100 frames per second
    windows = np.lib.stride_tricks.sliding_window_view(features, size, axis=0)
    # Screen candidate offsets using changes in energy every 200 ms.
    changes = windows[:, 0, 5::20] - windows[:, 0, 15::20]
    for i in range(0, len(windows) - size, 50):
        if (windows[i, 0].std() < 1 or
                np.count_nonzero(power[i:i + size, 0] > peak * .001) < 100):
            continue  # Skip silence and stationary sounds.
        distance = ((changes[i + size:] - changes[i]) ** 2).sum(axis=1)
        # Thresholds in log-power units from copied-phrase controls.
        for offset in np.flatnonzero(distance < 12):
            j = int(i + size + offset)
            # A constant log-energy offset represents a change in gain.
            if (windows[j] - windows[i]).std(axis=-1).max() < .48:
                return {"first_seconds": i / 100, "second_seconds": j / 100,
                        "window_seconds": size / 100}
    return None


def listening_metrics(audio):
    """Screen 16 kHz segments for long internal pauses and atypical speech level."""
    import numpy as np

    if not 3 * 16000 <= len(audio) <= 90 * 16000:
        return None, []
    # Compare relatively strong 100 ms windows so pauses don't drag down
    # a clip's level. This is an RMS screening measure, not integrated LUFS.
    frames = audio[:len(audio) // 1600 * 1600].reshape(-1, 1600)
    power = np.mean(frames ** 2, axis=1)
    db = 10 * np.log10(np.maximum(power, 1e-12))
    quiet = db < -55
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    pauses = [(int(a) / 10, int(b - a) / 10) for a, b in edges.reshape(-1, 2)
              if a > 0 and b < len(db) and b - a >= 30]
    if quiet.all():
        return None, [(0., len(audio) / 16000)]
    return float(np.percentile(db, 90)), pauses


def listening_warnings(measurements):
    """Return chapter-relative listening cues without changing transcript scores."""
    levels = [level for _, level, _ in measurements if level is not None]
    typical = median(levels) if len(levels) >= 5 else None
    warnings = []
    for entry, level, pauses in measurements:
        location = {"chapter": entry.get("chapter"), "segment": entry.get("segment")}
        start = entry.get("start_seconds", 0)
        if typical is not None and level is not None and abs(level - typical) >= 10:
            warnings.append({**location, "type": "level_outlier", "start_seconds": start,
                             "difference_db": round(level - typical, 1)})
        for offset, duration in pauses:
            warnings.append({**location, "type": "long_silence", "start_seconds": round(start + offset, 3),
                             "duration_seconds": duration})
    return warnings


def check_clip(entry, path, result, measurements):
    """Apply the same acoustic tests with or without a transcript."""
    if entry.get("duration_seconds", 0) > 90:
        return
    audio = load_audio(path)
    repeat = repeated_audio(audio)
    measurements.append((entry, *listening_metrics(audio)))
    if repeat:
        result["possible_replay"] = repeat
        result["status"] = "review"


def audio_checks(entries, *, show_progress=False):
    """Check WAVs in the rendering runtime without opening a transcript cache."""
    results, measurements = [], []
    for i, entry in enumerate(entries, 1):
        result = dict(chapter=entry.get("chapter"), segment=entry.get("segment"),
                      start_seconds=entry.get("start_seconds", 0), duration_seconds=entry["duration_seconds"],
                      status="skipped")
        if 3 <= entry["duration_seconds"] <= 90:
            result["status"] = "checked"
            check_clip(entry, Path(entry["audio"]), result, measurements)
        results.append(result)
        if show_progress and (i == 1 or i % 50 == 0 or i == len(entries)):
            print(f"  Audio checks {i}/{len(entries)}", flush=True)
    counts = Counter(r["status"] for r in results)
    return dict(mode="audio-checks", transcribed=0, restored=0,
                summary={k: counts[k] for k in ("checked", "skipped", "review")},
                listening_warnings=listening_warnings(measurements), segments=results,
                limitations="Acoustic checks only. Words, pronunciation and acting are unverified.")


def checkpoint(path: Path, cache: Path | None, model_key: str,
               device: str) -> tuple[Path | None, str | None, str]:
    """Reuse standard transcripts across devices, including original CPU v1."""
    if cache is None:
        return None, None, device
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    targets = {}
    for backend in ("cpu", "cuda"):
        profile = model_key if backend == "cpu" else model_key + ":cuda-int8_float32"
        key = hashlib.sha256(f"{profile}:{digest}".encode()).hexdigest()
        targets[backend] = cache / f"{key}.json"
    for backend in (device, "cpu" if device == "cuda" else "cuda"):
        try:
            value = json.loads(targets[backend].read_text(encoding="utf-8"))
            if isinstance(value, str):
                return targets[backend], value, backend
        except (OSError, ValueError):
            pass
    return targets[device], None, device


def eta(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def audit(entries: list[dict], transcribe, on_progress=lambda done, total, status: None,
          cache: Path | None = None, model_key: str = "default", *, device="cpu",
          check_audio=False, show_progress=False) -> dict:
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    if show_progress:
        print(f"  Checking {len(entries)} audio checkpoints...", flush=True)
    saved = [checkpoint(Path(e["audio"]), cache, model_key, device) for e in entries]
    restored = sum(text is not None for _, text, _ in saved)
    needed = len(entries) - restored
    if show_progress:
        print(f"  {restored}/{len(entries)} transcripts restored, {needed} remaining", flush=True)
    results = []
    measurements = []
    new = 0
    elapsed = 0.
    for index, (entry, (target, heard, backend)) in enumerate(zip(entries, saved), 1):
        path = Path(entry["audio"])
        cached = heard is not None
        if not cached:
            started = time.monotonic()
            heard = transcribe(path)
            if target is not None:
                temporary = target.with_suffix(".partial.json")
                temporary.write_text(json.dumps(heard, ensure_ascii=False), encoding="utf-8")
                temporary.replace(target)
            new += 1
            # The first transcription includes model loading and warm-up.
            if new > 1:
                elapsed += time.monotonic() - started
        result = {**entry, "heard": heard, **compare_text(entry["expected"], heard),
                  "transcript_device": backend, "cached": cached}
        if check_audio:
            check_clip(entry, path, result, measurements)
        result.pop("audio")
        results.append(result)
        on_progress(index, len(entries), result["status"])
        if show_progress and (not cached or index % 50 == 0 or index == len(entries)):
            remaining = needed - new
            estimate = eta(elapsed * remaining / (new - 1)) if new >= 2 else "estimating"
            timing = f" | ETA {estimate}" if remaining else ""
            print(f"\r  Transcripts {restored + new}/{len(entries)} ({restored} restored, "
                  f"{new} new, {remaining} left) | checked {index}/{len(entries)}{timing}     ",
                  end="", flush=True)
    counts = Counter(result["status"] for result in results)
    return {"summary": {status: counts[status] for status in ("pass", "minor", "review")},
            "restored": restored, "transcribed": new,
            "listening_warnings": listening_warnings(measurements), "segments": results,
            "limitations": "Speech recognition and replay detection can make mistakes. "
                           "Pronunciation and acting quality are not scored. "
                           "Review flags by listening. No audio is changed."}


class CudaFailure(Exception):
    """CUDA model initialization or inference failed, with checkpoints intact."""


def transcript_key(model, language):
    # Keep existing automatic-language checkpoints readable.
    base = f"{model}:faster-whisper-{version('faster-whisper')}:v1"
    return base if language is None else f"{base}:lang={language}"


def verify(args, device):
    from faster_whisper import WhisperModel

    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not entries:
        raise ValueError("manifest contains no audio segments")
    model = None
    load_seconds = 0.
    timings = []

    def transcribe(path):
        nonlocal model, load_seconds
        audio = load_audio(path)
        try:
            if model is None:
                print(f"\n  Loading local {args.model} speech verifier on {device.upper()}...", flush=True)
                before = time.monotonic()
                model = WhisperModel(args.model, device=device,
                                     compute_type="int8_float32" if device == "cuda" else "int8",
                                     cpu_threads=args.cpu_threads or min(8, os.cpu_count() or 1),
                                     local_files_only=args.offline)
                load_seconds = time.monotonic() - before
            before = time.monotonic()
            options = {"language": args.language} if args.language else {}
            segments, _ = model.transcribe(audio, beam_size=3, condition_on_previous_text=False, **options)
            text = " ".join(segment.text.strip() for segment in segments)
            timings.append(time.monotonic() - before)
            return text
        except (RuntimeError, ValueError, OSError) as exc:
            if device == "cuda":
                raise CudaFailure(str(exc)) from exc
            raise

    report = audit(entries, transcribe, cache=args.cache, device=device,
                   check_audio=True, show_progress=True,
                   model_key=transcript_key(args.model, args.language))
    report.update(model=args.model, language=args.language or "auto", load_seconds=load_seconds,
                  transcription_seconds=timings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial.json")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.out)
    print(f"\n  Audit: {report['summary']} | {args.out}", flush=True)
    return 0


def cuda_environment():
    """Make pip-installed NVIDIA libraries visible before the Linux loader starts."""
    env = os.environ.copy()
    if sys.platform.startswith("linux"):
        nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
        libs = [nvidia / name / "lib" for name in ("cublas", "cudnn")]
        paths = [str(path) for path in libs if path.is_dir()]
        if paths:
            if env.get("LD_LIBRARY_PATH"):
                paths.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    return env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpu-threads", type=int, choices=range(1, 9))
    ap.add_argument("--language", choices=["en"], help="Known English speech only. Default detects language.")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--cache", type=Path, help="directory for resumable transcription checkpoints")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--cuda-worker", action="store_true", help=argparse.SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    args = ap.parse_args(argv)
    if args.cuda_worker:
        try:
            return verify(args, "cuda")
        except CudaFailure as exc:
            print(f"\n  CUDA verification failed: {exc}", file=sys.stderr, flush=True)
            return 75

    # Isolate the GPU runtime. Missing native libraries can abort CTranslate2
    # without raising a Python exception. Exit also releases all VRAM on retry.
    if args.device != "cpu":
        cmd = [sys.executable, str(Path(__file__).resolve()), *argv, "--cuda-worker"]
        code = subprocess.run(cmd, env=cuda_environment()).returncode
        if code == -signal.SIGINT:
            return 130
        if args.device == "cuda" or code not in (75, -signal.SIGABRT, -signal.SIGSEGV):
            return code
        print("\n  CUDA unavailable. Resuming speech verification on CPU.", file=sys.stderr, flush=True)
    return verify(args, "cpu")


if __name__ == "__main__":
    raise SystemExit(main())
