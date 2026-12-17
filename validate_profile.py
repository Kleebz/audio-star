"""Exercise the real CLI and checkpoints using a private, disposable sample book."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from diagnostics import inventory, nvidia_devices
from profile_cli import ROOT

SAMPLE = ROOT / "samples/book_pipeline_smoke.txt"
VALIDATION_ROOT = ROOT / "out/validation"


def checkpoint_worker():
    import audiobook

    def interrupt(number):
        if number == 1:
            raise KeyboardInterrupt

    with ExitStack() as stack:
        return audiobook.run(stack, after_chapter=interrupt)


def fingerprint(path):
    return path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


def one(directory, pattern):
    matches = list(directory.rglob(pattern))
    if len(matches) != 1:
        raise ValueError(f"expected one {pattern} file")
    return matches[0]


def measure(command, log, peaks):
    with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
        try:
            while True:
                for gpu in nvidia_devices():
                    key = str(gpu["index"])
                    peaks[key] = max(peaks.get(key, 0), gpu["used_mib"])
                try:
                    return process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            process.terminate()
            raise


def run_check(profile, args, directory, result):
    python = str(profile.python)
    source = directory / "sample.txt"
    sample = SAMPLE.read_text(encoding="utf-8")
    # Produce more unique checkpoint paths in a single render for a longer trial.
    source.write_text("\n\n".join(sample.replace("Chapter 1", f"Chapter {2*i+1}")
                              .replace("Chapter 2\n", f"Chapter {2*i+2}\n")
                              for i in range(args.repeat)), encoding="utf-8")
    cache = directory / "cache"
    output = directory / "book"
    flags = [*profile.flags(), str(source), "--cache-dir", str(cache), "--out", str(output),
             "--keep-cache", "--sync-text"]
    if args.no_offline:
        flags.append("--no-offline")
    if args.no_audit:
        flags.append("--no-audit")
    peaks = result["sampled_device_peak_mib"]
    start = time.monotonic()
    with (directory / "local.log").open("w", encoding="utf-8") as log:
        result["stage"] = "first checkpoint"
        code = measure([python, str(Path(__file__).resolve()), "--checkpoint-worker", *flags], log, peaks)
        if code != 130:
            raise ValueError("expected the intentional checkpoint interruption")
        chapter = one(cache, "0001_*.wav")
        original = fingerprint(chapter)
        settings = json.loads(one(cache, "settings.json").read_text(encoding="utf-8"))
        result["render"] = {key: settings[key] for key in ("sample_rate", "device", "precision",
                            "decoder", "text_mode", "chunk_chars") if key in settings}
        if profile.engine == "qwen":
            result["render"].update(model=settings["model"], fast=bool(profile.options.get("fast")))
        if profile.engine == "adapter":
            result["render"]["adapter_sha256"] = settings["engine_version"].split()[-1]
        result["stage"] = "resume and export"
        code = measure([python, str(ROOT / "audiobook.py"), *flags], log, peaks)
        if code:
            raise ValueError("resumed render failed")
    elapsed = time.monotonic() - start
    result["stage"] = "check publication"
    if fingerprint(chapter) != original:
        raise ValueError("first chapter was changed during resume")
    result["reused_first_chapter"] = True
    index = one(output, "*.m4b.sync.json")
    data = json.loads(index.read_text(encoding="utf-8"))
    audio = one(output, "*.m4b")
    if (len(data["chapters"]) != 2 * args.repeat or not data["segments"]
            or hashlib.sha256(audio.read_bytes()).hexdigest() != data["audio"][0]["sha256"]
            or not one(output, "*.m4b.vtt").stat().st_size):
        raise ValueError("missing or inconsistent audio, chapter markers or synchronized text")
    if profile.options.get("audit") and not args.no_audit:
        audit = json.loads(one(output, "*.audit.json").read_text(encoding="utf-8"))
        result["audit"] = audit["summary"]
        result["listening_warnings"] = len(audit.get("listening_warnings", []))
    seconds = data["duration_ms"] / 1000
    result.update(stage="complete", status="passed", audio_seconds=seconds,
                  elapsed_seconds=round(elapsed, 3), realtime_factor=round(seconds / elapsed, 3),
                  chapters=len(data["chapters"]), segments=len(data["segments"]))
    print(f"Listen to {audio}", file=sys.stderr)


def validate(profile, argv):
    parser = argparse.ArgumentParser(description="Check a profile with the bundled two-chapter sample")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-offline", action="store_true", help="allow initial model downloads")
    parser.add_argument("--no-audit", action="store_true", help="skip the profile's speech audit")
    parser.add_argument("--repeat", type=int, default=1, help="copies of the sample in one book (1–50)")
    args = parser.parse_args(argv)
    if not 1 <= args.repeat <= 50:
        parser.error("--repeat must be between 1 and 50")
    root = VALIDATION_ROOT
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    print(f"Validation in {directory} • intentional stop after chapter 1, then resume", file=sys.stderr)
    machine = inventory(profile.python, profile)
    result = {"schema": 1, "status": "failed", "stage": "setup", "engine": profile.engine,
              "sample_sha256": hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
              "repeat": args.repeat, "audit": None, "sampled_device_peak_mib": {},
              "system": machine["system"], "runtime": machine["runtime"], "nvidia": machine["nvidia"]}
    try:
        run_check(profile, args, directory, result)
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        print(f"Validation failed at {result['stage']}: {exc}. See {directory / 'local.log'}", file=sys.stderr)
    report = directory / "report.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {report}", file=sys.stderr)
    if args.json:
        print(json.dumps(result, indent=2))
    elif result["status"] == "passed":
        print(f"Passed • {result['chapters']} chapters • {result['elapsed_seconds']} s including restart "
              f"• {result['realtime_factor']}x realtime")
        for index, peak in result["sampled_device_peak_mib"].items():
            print(f"NVIDIA device {index} • sampled whole-device peak {peak} MiB")
        if result["audit"] is not None:
            print(f"Speech audit {result['audit']} • {result['listening_warnings']} listening warnings")
        print("Listen before claiming narration quality. This test covers only the selected sample.")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    if sys.argv[1:2] != ["--checkpoint-worker"]:
        raise SystemExit("Use python audiobook.py --profile NAME --validate")
    del sys.argv[1]
    raise SystemExit(checkpoint_worker())
