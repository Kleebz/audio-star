"""Offline sample comparisons. Use .venv/bin/python benchmark.py --help."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, suppress
import hashlib
import math
import os
import random
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import tempfile
import time
import wave

from environments import ROOT, inventory, read, revision, save
from profile_cli import load_profile

OUTPUT = ROOT / "out/benchmarks"
SAMPLES = ("narration_prose", "expressive")
FIELDS = ("seconds", "cpu_tctl_c", "gpu_c", "used_mib", "util_pct", "gpu_w",
          "fan_pct", "sm_mhz", "memory_mhz", "thermal_hw", "thermal_sw", "free_mib")
QUERY = ("temperature.gpu,memory.used,utilization.gpu,power.draw,fan.speed,clocks.sm,clocks.mem,"
         "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,memory.free")
START = (66, 62)
CPU_ALERT = 85
CPU_EMERGENCY = 89
CPU_HOT_SECONDS = 3
CPU_WINDOW_SECONDS = 60
CPU_MAX_EVENTS = 3
GPU_STOP = 80


def sample(start):
    cpu = next((p.parent for p in Path("/sys/class/hwmon").glob("*/name")
                if p.read_text().strip() == "k10temp"), None)
    if not cpu or (cpu / "temp1_label").read_text().strip() != "Tctl":
        raise ValueError("No CPU Tctl reading. GPU comparison stopped.")
    raw = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=" + QUERY,
                                   "--format=csv,noheader,nounits"], text=True, timeout=2)
    row = [time.monotonic() - start, float((cpu / "temp1_input").read_text()) / 1000]
    for token in raw.strip().split(","):
        token = token.strip()
        if token in ("Active", "Not Active"):
            row.append(int(token == "Active"))
        else:
            try:
                number = float(token)
                row.append(number if math.isfinite(number) else None)
            except ValueError:
                row.append(None)
    if len(row) != len(FIELDS) or any(row[i] is None or not math.isfinite(row[i]) or row[i] <= 0 for i in (1, 2, 11)):
        raise ValueError("Temperature or GPU memory reading unavailable.")
    return row


def summarize(rows, audio_seconds):
    if len(rows) < 2:
        return {}
    elapsed = rows[-1][0] - rows[0][0]
    result = {"window_s": elapsed}
    for i, name in enumerate(FIELDS[1:], 1):
        values = [r[i] if i < len(r) else None for r in rows]
        result["peak_" + name if name != "free_mib" else "minimum_free_mib"] = (
            None if None in values else (min if name == "free_mib" else max)(values))
    wh = None
    if result["peak_gpu_w"] is not None and elapsed > 0:
        wh = sum((b[0] - a[0]) * (a[5] + b[5]) / 7200 for a, b in zip(rows, rows[1:]))
    result.update(gpu_wh=wh, average_gpu_w=wh * 3600 / elapsed if wh is not None else None,
                  gpu_wh_per_audio_hour=wh * 3600 / audio_seconds if wh is not None and audio_seconds else None)
    return result


def guard(row, starting=False, *, events=None):
    """Apply instantaneous limits first. Only supervised work tolerates a short CPU spike."""
    now, cpu, gpu = row[:3]
    if cpu >= CPU_EMERGENCY:
        raise ValueError(f"Stopped at CPU Tctl {cpu:g} C (emergency cutoff).")
    if gpu >= GPU_STOP or row[9] or row[10] or row[11] < 768:
        raise ValueError("Stopped at GPU temperature, throttling or VRAM limit. See telemetry.json.")
    if starting and (cpu > START[0] or gpu > START[1] or row[4] is None or row[4] > 15):
        raise ValueError("System is warm or busy. Allow cooldown before comparing.")
    if events is None:
        if cpu >= CPU_ALERT:
            raise ValueError("Stopped at high CPU temperature during preflight.")
        return
    active = events[-1] if events and events[-1]["below_s"] is None else None
    if cpu < CPU_ALERT:
        if active:
            active["below_s"] = now
        return
    if active is None:
        active = dict(first_s=now, last_s=now, peak_c=cpu, below_s=None)
        events.append(active)
        if len(events) >= CPU_MAX_EVENTS and now - events[-CPU_MAX_EVENTS]["first_s"] <= CPU_WINDOW_SECONDS:
            raise ValueError("Stopped after repeated CPU temperature spikes.")
    active.update(last_s=now, peak_c=max(cpu, active["peak_c"]))
    if now - active["first_s"] >= CPU_HOT_SECONDS:
        raise ValueError("Stopped at sustained high CPU temperature.")


def cooldown():
    """Require three consecutive acceptable readings before starting the clock."""
    start = time.monotonic()
    consecutive = 0
    for _ in range(60):
        row = sample(start)
        guard(row)
        if row[1] <= START[0] and row[2] <= START[1] and row[4] is not None and row[4] <= 15:
            consecutive += 1
            if consecutive == 3:
                return row
        else:
            consecutive = 0
        time.sleep(1)
    raise ValueError("System is warm or busy. Allow cooldown before comparing.")


def recovery_samples(start):
    """Observe recovery without a running worker. Exclude it from timing and energy."""
    samples = []
    for _ in range(20):
        time.sleep(.45)
        try:
            row = sample(start)
        except (ValueError, OSError, subprocess.SubprocessError):
            break
        samples.append(row)
        if row[1] < CPU_ALERT:
            break
    return samples


def supervise(command, folder, timeout, minimum_free):
    """The supervisor owns the process group, even if the audit worker re-execs."""
    rows, events = [], []
    child = None
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               AUDIOSTAR_BENCH_PARENT=str(os.getpid()), CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false")
    if len(command) > 1 and Path(command[1]).name == "bench_whisper.py":
        from audit_audio import cuda_environment
        env["LD_LIBRARY_PATH"] = cuda_environment().get("LD_LIBRARY_PATH", "")
    try:
        current = cooldown()
        start = time.monotonic()
        rows.append([0., *current[1:]])
        guard(rows[-1], True)
        if rows[-1][-1] < minimum_free:
            raise ValueError("Insufficient free VRAM before loading the model.")
        with (folder / "local.log").open("w") as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            while True:
                with suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=.45)
                rows.append(sample(start))
                guard(rows[-1], events=events)
                if rows[-1][0] >= timeout:
                    raise ValueError("Comparison exceeded its time budget.")
                if child.returncode is not None:
                    if child.returncode:
                        raise ValueError(f"Worker exited {child.returncode}. See local.log.")
                    return rows
    finally:
        if child and child.returncode != 0:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                child.wait(timeout=2)
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        record = dict(fields=FIELDS, samples=rows, cpu_events=events,
                      limits=dict(cpu_alert_c=CPU_ALERT, cpu_emergency_c=CPU_EMERGENCY,
                                  cpu_hot_seconds=CPU_HOT_SECONDS, cpu_max_events=CPU_MAX_EVENTS,
                                  cpu_window_seconds=CPU_WINDOW_SECONDS, gpu_stop_c=GPU_STOP))
        save(folder / "telemetry.json", record)
        if child and rows and rows[-1][1] >= CPU_ALERT:
            record["recovery"] = recovery_samples(start)
            save(folder / "telemetry.json", record)


def aggregate(trials):
    result = {}
    for key in trials[0]:
        values = [trial[key] for trial in trials]
        if all(type(v) in (float, int) for v in values):
            result[key] = {"median": median(values), "min": min(values), "max": max(values)}
    return result


def archived(path):
    # December pilot monitor files use the first six columns of FIELDS.
    result = {}
    for name in ("base", "fast"):
        item = read(path / (name + ".json"))
        rows = read(path / (name + ".monitor"))
        seconds = sum(item["duration"])
        result[name] = dict(audio_s=seconds, wall_s=item["wall"], setup_s=item["load"] + item["decoder_load"],
                            tokens_s=sum(item["times"]), decode_s=sum(item["decode"]),
                            wall_min_per_audio_hour=60 * item["wall"] / seconds,
                            telemetry=summarize(rows, seconds))
    return result


def smoke(folder, count, result):
    import validate_profile
    profile = load_profile("adapter-example")
    result["runtime"] = inventory(profile.python)
    trials = result["trials"] = []
    for i in range(count):
        trial = folder / str(i)
        trial.mkdir()
        item = {"sampled_device_peak_mib": {}}
        trials.append(item)
        validate_profile.run_check(profile, argparse.Namespace(repeat=1, no_offline=False, no_audit=True),
                                   trial, item)
        item["wall_min_per_audio_hour"] = 60 * item["elapsed_seconds"] / item["audio_seconds"]
    result["restart_summary"] = aggregate(trials)


def audit_fixtures(folder, clips):
    import numpy as np
    import soundfile as sf

    texts = [(ROOT / "samples" / (s + ".txt")).read_text().strip() for s in SAMPLES]
    waves = [sf.read(p, dtype="float32") for p in clips]
    (first, rate), (second, other) = waves
    if first.ndim != 1 or second.ndim != 1 or rate != other:
        raise ValueError("Use two mono sample WAVs at the same rate.")
    gap = np.zeros(rate // 4, dtype="float32")
    combined = np.concatenate([first, gap, second])
    if len(combined) <= 30 * rate:
        raise ValueError("The combined control must cover more than 30 seconds.")
    both = " ".join(texts)
    entries = []
    for name, audio, text in (("prose", first, texts[0]), ("dialogue", second, texts[1]),
                              ("long", combined, both), ("omission", second, both),
                              ("repeat", np.concatenate([first, gap, combined]), both)):
        path = folder / (name + ".wav")
        sf.write(path, audio, rate)
        entries.append(dict(audio=str(path), expected=text, chapter=name, segment=1,
                            duration_seconds=len(audio) / rate,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return entries


def archive_controls(folder, archive):
    """Score only exact cached transcripts. Never load Whisper or write its cache."""
    from audit_audio import checkpoint, compare_text, load_audio, repeated_audio, transcript_key

    results = {}
    for name in ("base", "fast"):
        take = folder / name
        take.mkdir()
        controls = audit_fixtures(take, [archive / f"{name}-{i}.wav" for i in range(2)])
        save(take / "manifest.json", controls[:2])
        observations = {}
        for control in controls:
            path = Path(control["audio"])
            _, heard, backend = checkpoint(path, archive / "aud", transcript_key("large-v3", None), "cuda")
            observations[control["chapter"]] = dict(
                transcript_device=backend if heard is not None else None,
                recognition=compare_text(control["expected"], heard) if heard is not None else None,
                replay=repeated_audio(load_audio(path)),
                duration_seconds=control["duration_seconds"], sha256=control["sha256"])
        results[name] = observations
    return results


def blind_review(folder, takes):
    """Randomize matched sample WAVs. The mapping stays outside the listening folder."""
    if takes[0].resolve() == takes[1].resolve():
        raise ValueError("Choose two different takes.")
    left, right = [read(t / "manifest.json") for t in takes]
    if not left or [(e["chapter"], e["expected"]) for e in left] != [
            (e["chapter"], e["expected"]) for e in right]:
        raise ValueError("The takes must contain matching passages in the same order.")
    listen = folder / "listen"
    listen.mkdir()
    key = {}
    lines = ["# Blind listening", "",
             "Compare A and B within each passage. The order can change between passages.",
             "Score each quality from 1 to 5. Record confirmed errors with timestamps.",
             "Keep possible speech recognition mistakes separate. Open the key only after scoring."]
    for i, items in enumerate(zip(left, right), 1):
        lines.extend(["", f"## Passage {i}", "", items[0]["expected"], "",
                      "| Clip | Pace | Expression | Pronunciation | Voice consistency | Transitions |",
                      "|---|---|---|---|---|---|"])
        order = [0, 1]
        random.SystemRandom().shuffle(order)
        for letter, index in zip("AB", order):
            src = Path(items[index]["audio"])
            if src.resolve().parent != takes[index].resolve() or src.is_symlink():
                raise ValueError("Expected a local sample WAV inside the take directory.")
            name = f"{i:02d}-{letter}.wav"
            # Copy unmodified PCM without any source filename or identifying metadata.
            with wave.open(str(src)) as original, wave.open(str(listen / name), "wb") as clip:
                clip.setparams(original.getparams())
                frames = original.readframes(original.getnframes())
                if not frames or len(frames) != (original.getnframes() * original.getnchannels()
                                                * original.getsampwidth()):
                    raise ValueError("Truncated trial audio.")
                clip.writeframes(frames)
            key[name] = str(src)
            lines.append(f"| [{letter}]({name}) | | | | | |")
        lines.extend(["", "Preferred take and reason", "", "Confirmed omissions", "",
                      "Confirmed repetitions", "", "Possible recognition errors", ""])
    (listen / "review.md").write_text("\n".join(lines), encoding="utf-8")
    save(folder / "key.json", key)
    return len(left)


def summarize_controls(segments, entries):
    if [s["chapter"] for s in segments] != [e["chapter"] for e in entries]:
        raise ValueError("Audit returned missing or reordered controls.")
    statuses = {s["chapter"]: s["status"] for s in segments}
    missed = [key for key in ("omission", "repeat") if statuses[key] != "review"]
    flagged = [key for key in ("prose", "dialogue", "long") if statuses[key] == "review"]
    return dict(statuses=statuses, missed_controls=missed, other_reviews=flagged,
                replay_detected=any(s.get("possible_replay") for s in segments if s["chapter"] == "repeat"))


def audit_experiment(folder, args, result):
    entries = audit_fixtures(folder, args.clips)
    # Include an unmeasured warm-up. Every trial forces fresh transcriptions,
    # including deliberately duplicated material (no cache hits).
    save(folder / "manifest.json", entries[:1] + entries * args.repeat)
    result.update(runtime=inventory(sys.executable, True), model="large-v3", beam=3,
                  revision=revision("Systran/faster-whisper-large-v3"),
                  audio_sha256=[e["sha256"] for e in entries])
    result["audit_device"] = args.audit_device
    cpu = args.audit_device == "cpu"
    for lang in ("auto", "en"):
        trial = folder / lang
        trial.mkdir()
        out = trial / "audit.json"
        cmd = [sys.executable, str(ROOT / "audit_audio.py"), "--manifest", str(folder / "manifest.json"),
               "--out", str(out), "--model", "large-v3", "--device", args.audit_device, "--offline"]
        cmd.extend(["--cpu-threads", "1"])
        if lang == "en":
            cmd.extend(["--language", lang])
        result["stage"] = lang
        rows = supervise(cmd, trial, 30 + args.repeat * (240 if cpu else 30), 0 if cpu else 5500)
        report = read(out)
        timings = report["transcription_seconds"]
        n = len(entries)
        if (len(timings) != 1 + args.repeat * n or report["restored"]
                or len(report["segments"]) != len(timings) or report["language"] != lang):
            raise ValueError("Unexpected transcript reuse or incomplete trial.")
        seconds = sum(e["duration_seconds"] for e in entries)
        trials = []
        for i in range(1, len(timings), n):
            elapsed = sum(timings[i:i+n])
            clean = sum(t for e, t in zip(entries, timings[i:i+n]) if e["chapter"] in ("prose", "dialogue", "long"))
            trials.append(dict(transcription_s=elapsed, clean_s=clean, min_per_audio_hour=60 * elapsed / seconds,
                               **summarize_controls(report["segments"][i:i+n], entries)))
        result[lang] = dict(load_s=report["load_seconds"], warmup_s=timings[0], trials=trials,
                            warm_summary=aggregate(trials),
                            telemetry=summarize(rows, 0 if cpu else seconds * args.repeat + entries[0]["duration_seconds"]))
    auto, english = (result[lang]["warm_summary"]["transcription_s"]["median"] for lang in ("auto", "en"))
    result["median_transcription_seconds_saved"] = auto - english
    result["control_reviews_needed"] = any(
        trial["missed_controls"] or trial["other_reviews"] or not trial["replay_detected"]
        for lang in ("auto", "en") for trial in result[lang]["trials"])


def whisper_controls(folder, clips, takes):
    """Use new and archived takes plus errors small enough for a real batch."""
    import numpy as np
    import soundfile as sf

    prose, dialogue, long, omission, _ = audit_fixtures(folder, clips)
    entries = [prose, dialogue]
    for n, take in enumerate(takes, 1):
        data = read(take / "manifest.json")
        if [item["expected"] for item in data] != [prose["expected"], dialogue["expected"]]:
            raise ValueError("Use the two unextended prose and dialogue takes.")
        for item in data:
            src = Path(item["audio"])
            if src.resolve().parent != take.resolve() or src.is_symlink():
                raise ValueError("Expected the take's own WAV files.")
            entries.append(dict(item, chapter=f"take{n}-{item['chapter']}",
                                sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    speech, rate = sf.read(prose["audio"], dtype="float32")
    repeat = np.concatenate([speech, np.zeros(rate // 4), speech])
    path = folder / "short-repeat.wav"
    sf.write(path, repeat, rate)
    entries.extend([omission, dict(prose, chapter="repeat", audio=str(path),
                                   duration_seconds=len(repeat) / rate,
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
    if any(e["duration_seconds"] > 30 for e in entries):
        raise ValueError("Batch needs eight clips under 30 seconds plus one long fallback.")
    return entries + [long]


def whisper_experiment(folder, args, result):
    from audit_audio import words
    entries = whisper_controls(folder, args.clips, args.takes)
    save(folder / "manifest.json", entries)
    result.update(runtime=inventory(sys.executable, True), model="large-v3", language="en",
                  beam=3, timestamps=True, revision=revision("Systran/faster-whisper-large-v3"))
    reference = None
    for size in (0, 4, 8):
        label = "standard" if not size else f"batch-{size}"
        result["stage"] = label
        trial = folder / label
        trial.mkdir()
        cmd = [sys.executable, str(ROOT / "bench_whisper.py"), str(trial), str(size), str(args.repeat)]
        rows = supervise(cmd, trial, 45 + 60 * args.repeat, 8500)
        run = read(trial / "workload.json")
        if len(run["trials"]) != args.repeat:
            raise ValueError("Incomplete batch experiment.")
        for i, timing in enumerate(run["trials"]):
            segments = read(trial / f"audit-{i}.json")["segments"]
            controls = summarize_controls(segments, entries)
            if reference is None:
                reference = segments
            timing.update(controls, transcript_differences=[
                s["chapter"] for s, r in zip(segments, reference) if words(s["heard"]) != words(r["heard"])],
                rating_differences=[s["chapter"] for s, r in zip(segments, reference) if s["status"] != r["status"]])
        seconds = entries[0]["duration_seconds"] + args.repeat * sum(e["duration_seconds"] for e in entries)
        result[label] = dict(**run, summary=aggregate(run["trials"]), telemetry=summarize(rows, seconds))
        save(folder / "report.json", result)
        if size == 4 and result[label]["telemetry"].get("minimum_free_mib", 0) < 3000:
            raise ValueError("Insufficient spare memory for larger batches.")


@contextmanager
def model_slot():
    """One live benchmark per checkout, including cooldown between trials."""
    import fcntl
    with (OUTPUT / ".model.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A model comparison is already in progress.") from None
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["smoke", "archive", "blind", "audit", "whisper", "standard", "fast", "pairs"])
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--takes", nargs=2, type=Path, help="two matched benchmark take directories")
    parser.add_argument("--audit-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--clips", nargs=2, type=Path, metavar=("PROSE", "DIALOGUE"))
    parser.add_argument("--panel", choices=["open", "mesh", "honeycomb", "closed"])
    parser.add_argument("--room-c", type=float)
    parser.add_argument("--supervised", action="store_true", help="confirm cooling and supervision for model runs")
    parser.add_argument("--extended", action="store_true", help="add pronunciation and longer passages")
    parser.add_argument("--runtime", type=Path, help="alternate isolated Qwen Python interpreter")
    args = parser.parse_args(argv)
    if args.suite == "archive" and not args.archive:
        parser.error("archive needs --archive DIRECTORY")
    if args.suite == "blind" and not args.takes:
        parser.error("blind needs --takes DIRECTORY DIRECTORY")
    if args.suite == "whisper" and (not args.clips or not args.takes or args.audit_device != "cuda"):
        parser.error("whisper requires CUDA, --clips PROSE.wav DIALOGUE.wav and --takes STANDARD FAST")
    if args.suite == "audit" and not args.clips:
        parser.error("audit needs --clips PROSE.wav DIALOGUE.wav")
    live = args.suite not in ("archive", "smoke", "blind")
    if live and (not args.supervised or not args.panel):
        parser.error("Live model tests require --supervised and --panel after checking cooling.")
    if args.extended and args.suite not in ("standard", "fast"):
        parser.error("Use --extended with single-passage Qwen trials.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=args.suite + "-", dir=OUTPUT))
    print(folder, flush=True)
    result = dict(suite=args.suite, status="failed", panel=args.panel, room_c=args.room_c,
                  repeat=args.repeat, extended=args.extended)
    try:
        if args.suite == "archive":
            result["historical"] = archived(args.archive)
            if (args.archive / "aud").is_dir():
                result["cached_controls"] = archive_controls(folder, args.archive)
        elif args.suite == "blind":
            result["passages"] = blind_review(folder, args.takes)
        elif args.suite == "smoke":
            smoke(folder, args.repeat, result)
        elif args.suite == "whisper":
            with model_slot():
                whisper_experiment(folder, args, result)
        elif args.suite == "audit":
            with model_slot():
                audit_experiment(folder, args, result)
        else:
            python = args.runtime or ROOT / (".venv-qwen-fast" if args.suite == "fast" else ".venv-qwen") / "bin/python"
            python = python.absolute()
            result["runtime"] = inventory(python)
            cmd = [str(python), str(ROOT / "bench_qwen.py"), str(folder), args.suite, str(args.repeat)]
            if args.extended:
                cmd.append("--extended")
            with model_slot():
                rows = supervise(cmd, folder, 120 + (330 if args.extended else 180) * (1 + args.repeat), 9600)
            result.update(read(folder / "workload.json"))
            result["warm_summary"] = aggregate(result["trials"][1:])
            duration = sum(t["audio_s"] for t in result["trials"])
            result["wall_s"] = rows[-1][0]
            # A pair test also decodes the same codes twice to verify equivalence.
            ordinary = args.suite != "pairs"
            result["telemetry"] = summarize(rows, duration if ordinary else None)
            if ordinary:
                result["wall_min_per_audio_hour"] = 60 * rows[-1][0] / duration
        result.update(status="passed", stage="complete")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = str(exc) or type(exc).__name__
        if args.suite == "pairs" and (folder / "workload.json").is_file():
            partial = read(folder / "workload.json")
            result["partial_trials"] = partial["trials"]
            if "stop_reason" in partial:
                result["error"] = partial["stop_reason"]
        logs = sorted(folder.rglob("telemetry.json"))
        if logs:
            result["attempted"] = {str(p.relative_to(folder)): summarize(read(p)["samples"], None)
                                   for p in logs}
        print(result["error"], file=sys.stderr)
        return 1
    finally:
        save(folder / "report.json", result)


if __name__ == "__main__":
    raise SystemExit(main())
