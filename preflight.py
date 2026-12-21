"""Local checks before a book render. No model weights or online lookups."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from qwen_staged import cache_status


def lock_paths(stack, paths, *, check_only=False):
    """Hold nonblocking OS locks until the CLI returns, even on interruption."""
    for path in sorted({p.resolve() for p in paths}, key=str):
        key = hashlib.sha256(os.fsencode(path)).hexdigest()
        lock = Path(tempfile.gettempdir()) / f"audio-star-{key}.lock"
        if check_only and not lock.exists():
            continue
        if lock.is_symlink():
            raise ValueError(f"Unsafe lock path: {lock}")
        handle = stack.enter_context(lock.open("a+b"))
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Another render is already using {path}") from exc


def human_size(size):
    return f"{size / 2**30:.2f} GiB" if size >= 2**30 else f"{size / 2**20:.1f} MiB"


def check_space(estimates):
    # Cache and exports often share a device. Charge that device only once.
    volumes = {}
    for path, size in estimates:
        base = path.resolve()
        while not base.exists() and base != base.parent:
            base = base.parent
        if not base.is_dir() or not os.access(base, os.W_OK | os.X_OK):
            raise ValueError(f"Not a writable directory: {base}")
        dev = base.stat().st_dev
        _, total = volumes.get(dev, (base, 0))
        volumes[dev] = (base, total + size)
    for base, total in volumes.values():
        available = shutil.disk_usage(base).free
        print(f"  Disk at {base}: {human_size(available)} free, ~{human_size(total)} additional")
        if available < total:
            raise ValueError(f"Insufficient estimated disk space at {base}. Choose another --out or --cache-dir.")


LANGUAGES = {"en": "English", "de": "German", "es": "Spanish", "fr": "French",
             "it": "Italian", "pt": "Portuguese", "zh": "Chinese", "ja": "Japanese",
             "ko": "Korean", "ru": "Russian"}
MARKERS = {
    "en": "the and with his her was had this that from would were they their",
    "de": "der die das und den dem ich nicht sich ist von ein eine auch",
    "fr": "les des une dans pour avec est qui que sur il elle pas mais",
    "es": "los las una del con que por para como pero sus al su este",
    "it": "gli della delle che per con era non una nel più anche come lui",
}


def text_language(chapters):
    # Sample throughout the book so that front matter alone cannot decide.
    stride = max(1, len(chapters) // 12)
    sample = " ".join(body[:3000] for _, body in chapters[::stride][:15])
    words = Counter(re.findall(r"[^\W\d_]+", sample.casefold()))
    scores = Counter({code: sum(words[w] for w in markers.split())
                      for code, markers in MARKERS.items()})
    (code, top), (_, second) = scores.most_common(2)
    if top >= max(12, sum(words.values()) * .04, second * 2):
        return code
    return ""


def check_text(chapters, language, narration, require_english):
    declared = (language or "").lower().replace("_", "-").split("-")[0]
    detected = text_language(chapters)
    print(f"  Language: source {language or 'undeclared'}, text sample "
          f"{LANGUAGES.get(detected, 'uncertain')}, narration {narration}")
    if declared and detected and declared != detected:
        print("  Warning: EPUB language and sampled text disagree.")
    flags = []
    for i, (title, text) in enumerate(chapters, 1):
        heading = re.sub(r"^\d+_", "", title).replace("_", " ")
        match = re.search(r"\b(copyright|all rights reserved|table of contents|index|footnotes?|"
                          r"endnotes?|bibliography|references|license|imprint)\b",
                          heading + " " + text[:150], re.I)
        if match or (len(chapters) > 1 and len(text.split()) < 30):
            flags.append(f"{i} ({match[0] if match else 'very short'})")
    if flags:
        print("  Review chapters with --inspect: " + ", ".join(flags) + ". Kept these sections.")
    likely = detected or declared
    if likely and likely not in ("en", "eng", "english", "und", "mul", "zxx") and narration.lower() in ("english", "en"):
        message = "Possible language mismatch. Verify with --inspect and set --lang explicitly."
        if require_english:
            raise ValueError(message)
        print("  Warning: " + message)


def free_vram():
    try:
        import torch
        return torch.cuda.mem_get_info()[0] / 2**20
    except (ImportError, OSError, AssertionError, RuntimeError, AttributeError):
        return None


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name()
    except (ImportError, OSError, AssertionError, RuntimeError, AttributeError):
        return None


def preflight(args, chapters, metadata, settings, jobs, root, old, destination, source):
    rate = settings["sample_rate"]
    status = cache_status(jobs, root, rate, old)
    if args.cached_only and status["completed_chapters"] < len(jobs):
        raise ValueError("cached-only export needs complete chapters. Rerun with --keep-cache to restore audio.")
    count = max(1, sum(status[key] for key in ("audio_segments", "token_only_segments", "missing_segments")))
    new = status["missing_segments"] / count
    decode = new + status["token_only_segments"] / count
    words = sum(len(body.split()) for _, body in chapters)
    seconds = words * 60 / (170 * args.speed)
    audio = seconds * (rate * 2 if args.format == "wav" else args.bitrate * 125)
    staged = settings.get("decoder") == "staged"
    print(f"Preflight: {metadata.title} • {len(chapters)} chapter(s) • {words:,} words")
    print(f"  Destination: {destination.resolve()}")
    print(f"  Audio: ~{seconds / 60:.1f} min at {170 * args.speed:g} WPM, ~{human_size(audio)} {args.format.upper()}")
    print(f"  Segments: {status['audio_segments']} audio, {status['token_only_segments']} token-only, "
          f"{status['missing_segments']} need synthesis")
    if args.audit:
        print("  Checks: audio plus Whisper transcription")
    elif args.audio_checks:
        print("  Checks: replay, silence and volume only")
    if args.fast:
        print(f"  Faster-Qwen text mode: {settings['text_mode']}")
    card = gpu_name() if staged and settings["device"] == "cuda" else None
    cpp = args.engine == "qwen-cpp"
    if cpp:
        from diagnostics import nvidia_devices
        devices = nvidia_devices()
        if len(devices) == 1:
            card = devices[0]["name"]
            print(f"  GPU memory free: {devices[0]['free_mib']} MiB")
    minutes = None
    audit = 0
    if cpp and "1080 Ti" in (card or ""):
        # Local median of eleven warm passes through the eight sample passages.
        minutes = seconds / 60 * new / 2.29
    elif staged and settings.get("precision") == "float32" and "1080 Ti" in (card or ""):
        # Local matched 1080 Ti timings, token generation + waveform decode.
        small = args.qwen_size == "0.6b"
        factor = (1.60 if small else 1.27) if args.fast else .58
        minutes = seconds / 60 * (new / factor + (decode - new) * .042) * args.speed
    if minutes is not None:
        print(f"  Remaining synthesis and decode: ~{minutes / 60:.2f} h on GTX 1080 Ti "
              "(short-test estimate, excludes setup, audit and export)")
        if args.audit:
            audit = seconds / 60 * (.846 if args.audit_device == "cpu" else .092)
            print(f"  Full uncached audit: ~{audit:.1f} min assuming "
                  f"{'CPU' if args.audit_device == 'cpu' else 'CUDA'} (cached transcripts reduce this)")
    elif (staged or cpp) and decode:
        print(f"  No runtime estimate for {card or settings['device']}. Use --validate with your profile.")
    if settings["device"] == "cuda" and (decode or (args.audit and args.audit_device != "cpu")):
        free = free_vram()
        if free is None:
            print("  Warning: free GPU memory unavailable.")
        else:
            print(f"  GPU memory free: {free:.0f} MiB")
            threshold = 8200 if new and args.qwen_size == "1.7b" else 4600 if decode else 3200
            if staged and free < threshold:
                print("  Warning: low free VRAM for this stage. Close other GPU applications before rendering.")
    # Mono 16-bit audio for both missing segments and assembled chapters.
    incomplete = 1 - status["completed_chapters"] / len(jobs)
    cache = seconds * rate * 2 * (decode + incomplete)
    if staged:
        cache += new * seconds * 12.5 * 16 * 2 + status["missing_segments"] * 12000
    extras = source.stat().st_size if args.library and source.suffix.lower() == ".epub" else 0
    # An optional readalong remux and its ZIP can coexist with the M4B.
    output = audio * (3 if args.readalong_epub else 1) + extras
    space = [(root, cache * 1.15 + words * 30), (destination, output * 1.15 + words * 60)]
    check_space(space)
    check_text(chapters, metadata.language, settings["lang"],
               bool(new and args.engine in ("qwen", "qwen-cpp") and not args.lang and not args.cached_only))
    return {"words": words, "minutes": None if minutes is None else minutes + audit,
            "space": [(str(path), size) for path, size in space]}
