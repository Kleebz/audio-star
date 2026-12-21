"""Guarded Qwen sample worker for benchmark.py. Never reads a book or a queue."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from time import monotonic

from benchmark import ROOT, SAMPLES
from environments import revision, save

SEED = 342
MODEL_RATE = 24000


def check_trial_memory(cuda, folder, result, stage):
    # Keep the high-water mark for this stage, including any previous pair.
    # A repeat may need more space than the initial single-passage pilot.
    free, _ = cuda.mem_get_info()
    extra = max(0, cuda.max_memory_allocated() - cuda.memory_allocated())
    required = extra + 1536 * 2**20
    measured = dict(free_mib=free / 2**20, required_mib=required / 2**20)
    result["trials"][-1][stage + "_memory"] = measured
    if free < required:
        result["stop_reason"] = (f"Insufficient VRAM for paired {stage}. "
                                 f"Free {free / 2**20:.0f} MiB, need {required / 2**20:.0f} MiB.")
    save(folder / "workload.json", result)
    if free < required:
        raise ValueError(result["stop_reason"])


def passages(extended):
    from narration import narration_chunks
    result = []
    for name in SAMPLES + (("pronunciation", "model_eval_longer") if extended else ()):
        text = (ROOT / "samples" / (name + ".txt")).read_text().strip()
        if len(text) <= 550:
            result.append((name, text))
        else:
            for i, chunk in enumerate(narration_chunks(text, {}, 550, .45, .15, continuous_context=True)):
                result.append((f"{name}-{i}", chunk.text))
    return result


def export(folder, entries):
    from audiobook import concat_chapters
    from render_output import validate_audio
    paths = [Path(e["audio"]) for e in entries]
    titles = [e["chapter"] for e in entries]
    durations = [e["duration_seconds"] for e in entries]
    target = folder / "comparison.m4b"
    concat_chapters(paths, titles, durations, "m4b", target, folder, 64, "Comparison")
    validate_audio(target, sum(durations), MODEL_RATE, "Comparison", None, None, list(zip(titles, durations)))


def check_pair(reference, paired):
    import numpy as np
    if len(reference) != 2 or len(paired) != 2:
        raise ValueError("Pair returned an unexpected waveform count.")
    correlations = []
    for a, b in zip(reference, paired):
        if len(a) != len(b):
            raise ValueError("Paired waveform length differs from single decode.")
        r = float(np.corrcoef(a, b)[0, 1])
        if not np.isfinite(r) or r < .99:
            raise ValueError("Paired waveform failed the order or similarity check.")
        correlations.append(r)
    return correlations


def run(folder, suite, repeats, extended):
    import numpy as np
    import soundfile as sf
    import torch
    from engines import load_engine, QWEN_BASE_MODEL
    from narration import clean_audio
    from qwen_staged import (generate_standard, generate_tokens, release_cuda, QwenGpuDecoder,
                             save_tokens, read_tokens, decode_group)

    ref = ROOT / "voices/american-literary.wav"
    transcript = ref.with_suffix(".txt").read_text().strip()
    samples = passages(extended)
    texts = [text for _, text in samples]
    pairs = suite == "pairs"
    trials = []
    result = dict(model=QWEN_BASE_MODEL, revision=revision(QWEN_BASE_MODEL), text_mode="full",
                  device=torch.cuda.get_device_name(0), dtype="float32", pace=1., seed=SEED,
                  reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                  transcript_sha256=hashlib.sha256(transcript.encode()).hexdigest(),
                  text_sha256=hashlib.sha256("\n".join(texts).encode()).hexdigest(), trials=trials)
    start = monotonic()
    torch.manual_seed(SEED)
    engine = load_engine("qwen", ref.stem, "English", 1., "cuda", None, "float32", "cpu",
                         str(ref), transcript, "full", base_model=QWEN_BASE_MODEL)
    if suite == "fast":
        from qwen_fast import GraphTalker
        engine = GraphTalker(engine)
    result["talker_setup_s"] = monotonic() - start
    torch.cuda.reset_peak_memory_stats()
    for i in range(repeats + 1):
        take = folder / str(i)
        take.mkdir()
        start = monotonic()
        codes = []
        for text in texts:
            torch.manual_seed(SEED)
            codes.append(generate_tokens(engine, text))
        trial = dict(tokens_s=monotonic() - start)
        trials.append(trial)
        for j, tokens in enumerate(codes):
            save_tokens(take / f"{j}.npz", tokens)
        if pairs:
            check_trial_memory(torch.cuda, folder, result, "generation")
            torch.manual_seed(SEED)
            start = monotonic()
            group = generate_standard(engine, texts)
            trial["paired_tokens_s"] = monotonic() - start
            trial["single_steps"] = [len(t.codes) - t.reference_steps for t in codes]
            trial["paired_steps"] = [len(t.codes) - t.reference_steps for t in group]
            for j, tokens in enumerate(group):
                save_tokens(take / f"pair-{j}.npz", tokens)
        save(folder / "workload.json", result)
    del engine
    release_cuda()
    start = monotonic()
    decoder = QwenGpuDecoder(QWEN_BASE_MODEL, "float32", 1.)
    result["decoder_setup_s"] = monotonic() - start
    torch.cuda.reset_peak_memory_stats()
    for i, trial in enumerate(trials):
        take = folder / str(i)
        codes = [read_tokens(take / f"{j}.npz") for j in range(len(texts))]
        start = monotonic()
        waves = [decoder.decode(t) for t in codes]
        trial["decode_s"] = monotonic() - start
        if pairs:
            check_trial_memory(torch.cuda, folder, result, "decode")
            start = monotonic()
            pair = decode_group(decoder.tokenizer, codes, 1.)
            trial["paired_decode_s"] = monotonic() - start
            trial["correlation"] = check_pair(waves, pair)
            # Independent decode of generated pairs keeps the two experiments separate.
            waves.extend(decoder.decode(read_tokens(take / f"pair-{j}.npz")) for j in range(2))
        start = monotonic()
        entries = []
        for j, wav in enumerate(waves):
            name, text = samples[j % len(samples)]
            if j >= len(samples):
                name = "pair-" + name
            path = take / (name + ".wav")
            audio = clean_audio(wav, MODEL_RATE)
            sf.write(path, audio, MODEL_RATE)
            entries.append(dict(audio=str(path), chapter=name, expected=text, segment=j + 1,
                                duration_seconds=len(audio) / MODEL_RATE,
                                raw_over_range=int(np.count_nonzero(np.abs(wav) >= 1.))))
        trial["assembly_s"] = monotonic() - start
        trial["audio_s"] = sum(e["duration_seconds"] for e in entries)
        save(take / "manifest.json", entries)
        save(folder / "workload.json", result)
    del decoder
    release_cuda()
    from environments import read
    for i, trial in enumerate(trials):
        take = folder / str(i)
        entries = read(take / "manifest.json")
        start = monotonic()
        export(take, entries)
        trial["export_s"] = monotonic() - start
        if not pairs:
            trial["stages_s"] = sum(trial[k] for k in ("tokens_s", "decode_s", "assembly_s", "export_s"))
            trial["stage_min_per_audio_hour"] = 60 * trial["stages_s"] / trial["audio_s"]
        save(folder / "workload.json", result)


if __name__ == "__main__":
    if os.getenv("AUDIOSTAR_BENCH_PARENT") != str(os.getppid()):
        raise SystemExit("Use benchmark.py with cooling checks.")
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), "--extended" in sys.argv)
