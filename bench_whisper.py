"""Offline Whisper comparison worker. Uses only the benchmark's sample manifest."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from time import monotonic

from audit_audio import audit, load_audio
from environments import read, save


def transcribe(model, pipeline, waves, size):
    """Keep exact clip boundaries and use normal decoding for anything over 30 s."""
    import numpy as np

    texts = [None] * len(waves)
    options = dict(language="en", beam_size=3, condition_on_previous_text=False)
    short = [i for i, w in enumerate(waves) if len(w) <= 30 * 16000]
    started = monotonic()
    if pipeline is not None:
        for start in range(0, len(short), size):
            ids = short[start:start + size]
            # Align starts to whole seconds so the returned 10 ms seek values
            # unambiguously identify each input, including silent clips.
            clips, spans, by_seek = [], [], {}
            offset = 0
            for index in ids:
                w = waves[index]
                by_seek[offset * 100] = index
                end = offset + len(w) / 16000
                spans.append({"start": offset, "end": end})
                pad = -len(w) % 16000
                clips.append(np.pad(w, (0, pad)))
                offset += (len(w) + pad) // 16000
                texts[index] = ""
            segments, _ = pipeline.transcribe(
                np.concatenate(clips), clip_timestamps=spans, vad_filter=False, batch_size=size,
                without_timestamps=False, **options)
            for segment in segments:
                if segment.seek not in by_seek:
                    raise ValueError("Unexpected clip offset in batched transcription")
                i = by_seek[segment.seek]
                texts[i] = (texts[i] + " " + segment.text.strip()).strip()
    else:
        for i in short:
            segments, _ = model.transcribe(waves[i], **options)
            texts[i] = " ".join(s.text.strip() for s in segments)
    elapsed = monotonic() - started
    for i, text in enumerate(texts):
        if text is None:
            segments, _ = model.transcribe(waves[i], **options)
            texts[i] = " ".join(s.text.strip() for s in segments)
    return texts, dict(short_s=elapsed, transcription_s=monotonic() - started,
                       short_clips=len(short), long_clips=len(waves) - len(short))


def run(folder, size, repeats):
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    entries = read(folder.parent / "manifest.json")
    waves = [load_audio(Path(e["audio"])) for e in entries]
    start = monotonic()
    model = WhisperModel("large-v3", device="cuda", compute_type="int8_float32",
                         cpu_threads=1, local_files_only=True)
    pipeline = BatchedInferencePipeline(model=model) if size else None
    result = dict(setup_s=monotonic() - start, size=size, trials=[])
    _, result["warmup"] = transcribe(model, pipeline, waves[:1], size)
    for i in range(repeats):
        start = monotonic()
        texts, timing = transcribe(model, pipeline, waves, size)
        spoken = iter(texts)
        report = audit(entries, lambda _: next(spoken), check_audio=True, device="cuda")
        timing["with_checks_s"] = monotonic() - start
        save(folder / f"audit-{i}.json", report)
        result["trials"].append(timing)
        save(folder / "workload.json", result)
        print(timing, flush=True)


if __name__ == "__main__":
    if os.getenv("AUDIOSTAR_BENCH_PARENT") != str(os.getppid()):
        raise SystemExit("Use benchmark.py under supervision.")
    run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
