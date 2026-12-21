"""Resumable two-pass Qwen 12 Hz rendering, with only one model on CUDA at a time."""
from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np

from engines import finish_qwen_audio, qwen_model_snapshot
from narration import (Chunk, atomic_wav, cache_key, clean_audio, narration_chunks,
                       segment_cache_path, valid_wav)


class ContextExhausted(ValueError):
    """Only this failure is retried with smaller pieces of the same text."""


@dataclass(frozen=True)
class ChapterJob:
    target: Path
    segments: Path
    chunks: list[Chunk]
    paragraph_pause: float = .45
    sentence_pause: float = .15
    replacements: dict[str, str] | None = None
    preserve_lines: bool = False

    def _split(self, chunk: Chunk) -> list[Chunk]:
        source = chunk.source_text or chunk.text
        size = max(len(source), len(chunk.text))
        if size <= 32:
            raise ContextExhausted("Context exhausted even on a short passage. Try a shorter voice reference.")
        limit = 320 if size > 320 else max(32, (size + 1) // 2)
        parts = narration_chunks(source, self.replacements or {}, limit,
                                 self.paragraph_pause, self.sentence_pause,
                                 preserve_lines=self.preserve_lines, continuous_context=True)
        # A multi-word pronunciation rule could straddle the new boundary.
        spoken = "".join("".join(c.text.split()) for c in parts)
        if len(parts) < 2 or spoken != "".join(chunk.text.split()):
            raise ContextExhausted("Cannot split this passage without changing the narration. "
                                   "Check pronunciation overrides and the voice reference.")
        parts[-1] = replace(parts[-1], pause=chunk.pause)
        return parts

    def pieces(self, wav: Path, chunk: Chunk, *, split=False):
        # The directory commits a deterministic split before the first child
        # is generated. Other segments retain their original checkpoint names.
        folder = wav.with_suffix(".parts")
        if folder.is_symlink():
            raise ValueError(f"Unsafe split cache: {folder}")
        if not split and not folder.is_dir():
            yield wav, chunk
            return
        parts = self._split(chunk)
        if split:
            folder.mkdir(parents=True, exist_ok=True)
        for i, part in enumerate(parts):
            yield from self.pieces(segment_cache_path(folder, i, part), part)

    def waves(self):
        return [piece for i, chunk in enumerate(self.chunks)
                for piece in self.pieces(segment_cache_path(self.segments, i, chunk), chunk)]


@dataclass(frozen=True)
class SpeechTokens:
    codes: np.ndarray
    reference_steps: int

    def validate(self):
        # Qwen's 12 Hz codec has a semantic codebook followed by 15 residuals.
        codes = self.codes
        if (codes.ndim != 2 or codes.shape[1] != 16 or codes.dtype.kind not in "iu"
                or not 0 <= self.reference_steps < len(codes)
                or codes.min() < 0 or codes[:, 0].max() >= 4096
                or codes[:, 1:].max() >= 2048):
            raise ValueError("Invalid Qwen 12 Hz speech-token checkpoint")
        return self


def read_tokens(path: Path) -> SpeechTokens | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            steps = data["reference_steps"]
            if steps.ndim != 0 or steps.dtype.kind not in "iu":
                return None
            return SpeechTokens(data["codes"], int(steps)).validate()
    except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError, BadZipFile):
        return None


def save_tokens(path: Path, tokens: SpeechTokens) -> None:
    tokens.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    with tmp.open("wb") as output:
        np.savez(output, codes=tokens.codes.astype(np.uint16),
                 reference_steps=np.int64(tokens.reference_steps))
    tmp.replace(path)


class _TokensReady(Exception):
    """Short-circuit the upstream wrapper at its waveform-decoder boundary."""


def generate_tokens(engine, text: str) -> SpeechTokens:
    if hasattr(engine, "tokens"):
        return engine.tokens(text)
    return generate_standard(engine, [text])[0]


def generate_standard(engine, texts: list[str]) -> list[SpeechTokens]:
    """Single production passage or a supervised standard-Qwen comparison pair."""
    if len(texts) not in (1, 2):
        raise ValueError("Expected one passage or a pair")
    # Keep the exact upstream generation path, including voice prompt,
    # sampling defaults, context, and prepended reference codes. Do not
    # reproduce the evolving private talker/tokenization implementation.
    tokenizer = engine.model.model.speech_tokenizer
    prompt = engine.reference_prompt
    ref = prompt[0].ref_code if prompt else None
    reference_steps = int(ref.shape[0]) if ref is not None else 0
    captured = None

    def capture(items):
        nonlocal captured
        if len(items) != len(texts):
            raise ValueError("Staged Qwen expects one token sequence per segment")
        captured = [SpeechTokens(item["audio_codes"].detach().cpu().numpy(), reference_steps).validate()
                    for item in items]
        raise _TokensReady()

    # Transformers logs the same harmless default once per utterance.
    log = logging.getLogger("transformers.generation.utils")

    def keep_warning(record):
        return not record.getMessage().startswith("Setting `pad_token_id` to `eos_token_id`")

    with patch.object(tokenizer, "decode", capture):
        log.addFilter(keep_warning)
        try:
            engine.synthesize(texts[0] if len(texts) == 1 else texts)
        except _TokensReady:
            if captured is not None:
                return captured
            raise
        finally:
            log.removeFilter(keep_warning)
    raise RuntimeError("Qwen did not call its expected speech-token decoder")


def decode_tokens(tokenizer, tokens: SpeechTokens, speed: float) -> np.ndarray:
    return decode_group(tokenizer, [tokens], speed)[0]


def decode_group(tokenizer, sequences: list[SpeechTokens], speed: float) -> list[np.ndarray]:
    import torch

    if len(sequences) not in (1, 2):
        raise ValueError("Expected one sequence or a pair")
    items = [{"audio_codes": torch.from_numpy(t.validate().codes.astype(np.int64))} for t in sequences]
    wavs, rate = tokenizer.decode(items)
    if len(wavs) != len(items):
        raise ValueError("Qwen returned an unexpected number of waveforms")
    # Trim reference context relative to each individual, unpadded waveform.
    result = []
    for tokens, wav in zip(sequences, wavs):
        cut = int(tokens.reference_steps / len(tokens.codes) * wav.shape[0])
        result.append(finish_qwen_audio(wav[cut:], rate, speed))
    return result


class QwenGpuDecoder:
    def __init__(self, model_id: str, precision: str, speed: float):
        from qwen_tts import Qwen3TTSTokenizer
        import torch

        path = Path(qwen_model_snapshot(model_id)) / "speech_tokenizer"
        self.tokenizer = Qwen3TTSTokenizer.from_pretrained(
            str(path), device_map="cuda:0", dtype=getattr(torch, precision),
            attn_implementation="eager")
        self.speed = speed
        if self.tokenizer.model.device.type != "cuda":
            raise RuntimeError("Staged Qwen decoder did not load on CUDA")

    def decode(self, tokens: SpeechTokens) -> np.ndarray:
        return decode_tokens(self.tokenizer, tokens, self.speed)


def release_cuda() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_cuda_oom(exc):
    torch = sys.modules.get("torch")
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", ())
    return isinstance(exc, oom) or "cuda out of memory" in str(exc).lower()


def _run_pass(label, todo, total, factory, process):
    restored = total - len(todo)
    print(f"{label} — {restored}/{total} complete, {len(todo)} remaining", flush=True)
    started = time.monotonic()
    model = None
    try:
        for new, (chapter, segment, wav, chunk) in enumerate(todo, 1):
            for attempt in range(2):
                try:
                    if model is None:
                        model = factory()
                    process(model, chapter, wav, chunk)
                    break
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    location = f"{label}, chapter {chapter}, segment {segment}"
                    if attempt:
                        raise RuntimeError(f"{location}: CUDA out of memory after one retry. {exc}") from exc
                # Outside the except block so the traceback cannot retain the
                # old model while its replacement is being constructed.
                model = None
                release_cuda()
                print(f"\n{location}: CUDA out of memory. Reloading and retrying once.", flush=True)
            left = len(todo) - new
            if new == 1:
                warm = time.monotonic()
            eta = ""
            if left and new > 1:
                seconds = round((time.monotonic() - warm) * left / (new - 1))
                eta = f" | ETA {seconds//3600}:{seconds//60%60:02d}:{seconds%60:02d}"
            print(f"\r  {restored + new}/{total} segments ({restored} restored, {new} new, "
                  f"{left} left) | chapter {chapter}, segment {segment}{eta}        ", end="", flush=True)
    finally:
        model = None
        release_cuda()
    print(f"\n  {label} finished in {time.monotonic() - started:.1f}s", flush=True)


def prepare_audio(jobs: list[ChapterJob], rate: int, talker_factory, decoder_factory) -> None:
    """Checkpoint all missing tokens, release talker, then decode missing WAVs."""
    def remaining():
        pending = []
        total = 0
        for chapter, job in enumerate(jobs, 1):
            waves = job.waves()
            total += len(waves)
            if not valid_wav(job.target, rate):
                pending.extend((chapter, segment, wav, chunk)
                               for segment, (wav, chunk) in enumerate(waves, 1)
                               if not valid_wav(wav, rate))
        return total, pending

    total, pending = remaining()
    if not pending:
        print(f"All {total} segments already cached as audio.", flush=True)
        return
    missing = [item for item in pending if read_tokens(item[2].with_suffix(".npz")) is None]

    split = False

    def generate(talker, chapter, wav, chunk):
        nonlocal split
        if not wav.with_suffix(".parts").is_dir():
            try:
                tokens = generate_tokens(talker, chunk.text)
            except ContextExhausted:
                pass
            else:
                save_tokens(wav.with_suffix(".npz"), tokens)
                return
            # Leave the handler before retrying to release failed CUDA tensors.
            split = True
            print(f"\nContext limit in chapter {chapter}, {wav.stem}. Retrying smaller pieces.", flush=True)
        # A CUDA reload may also re-enter this parent after some children succeeded.
        for path, part in jobs[chapter - 1].pieces(wav, chunk, split=True):
            if not valid_wav(path, rate) and read_tokens(path.with_suffix(".npz")) is None:
                generate(talker, chapter, path, part)

    def decode(decoder, chapter, wav, chunk):
        tokens = read_tokens(wav.with_suffix(".npz"))
        if tokens is None:
            raise ValueError(f"Missing or invalid speech tokens: {wav.with_suffix('.npz')}")
        atomic_wav(wav, clean_audio(decoder.decode(tokens), rate), rate)

    _run_pass("Stage 1/2: speech tokens", missing, total, talker_factory, generate)
    if split:
        total, pending = remaining()
    _run_pass("Stage 2/2: GPU waveform decoding", pending, total, decoder_factory, decode)


def legacy_cpu_cache(chapters_dir: Path, settings: dict) -> Path:
    """Require an exact legacy CPU-decoder match, never a best-effort guess."""
    legacy = {**settings, "decoder": "cpu"}
    path = chapters_dir.parent / cache_key(legacy)
    try:
        actual = json.loads((path / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"No matching CPU-decoder cache at {path}; retain the original synthesis options") from exc
    if actual != legacy:
        raise ValueError(f"CPU-decoder cache settings do not match: {path}")
    return path


def reusable_waves(jobs: list[ChapterJob], root: Path, old: Path, rate: int):
    for job in jobs:
        for target in [job.target, *(wav for wav, _ in job.waves())]:
            source = old / target.relative_to(root)
            if not valid_wav(target, rate) and valid_wav(source, rate):
                yield source, target


def reuse_cpu_audio(jobs: list[ChapterJob], root: Path, old: Path, rate: int) -> int:
    """Import only complete, validated WAVs without modifying the old cache."""
    count = 0
    for source, target in reusable_waves(jobs, root, old, rate):
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".reuse.tmp")
        tmp.unlink(missing_ok=True)
        try:
            os.link(source, tmp)  # Same filesystem: do not duplicate hours of PCM.
        except OSError:
            shutil.copyfile(source, tmp)
        tmp.replace(target)
        count += 1
    return count


def cache_status(jobs: list[ChapterJob], root: Path, rate: int, old: Path | None = None) -> dict:
    reused = {target for _, target in reusable_waves(jobs, root, old, rate)} if old else set()

    def available(path):
        return path in reused or valid_wav(path, rate)

    complete = audio = tokens = missing = 0
    for job in jobs:
        waves = job.waves()
        if available(job.target):
            complete += 1
            audio += len(waves)
            continue
        for wav, _ in waves:
            if available(wav):
                audio += 1
            elif read_tokens(wav.with_suffix(".npz")) is not None:
                tokens += 1
            else:
                missing += 1
    return {"chapters": len(jobs), "completed_chapters": complete, "audio_segments": audio,
            "token_only_segments": tokens, "missing_segments": missing, "reusable_wavs": len(reused)}


def compact_cache(jobs: list[ChapterJob], rate: int) -> int:
    """Prune only entire recoverable chapters. Keep legacy/mixed chapters intact."""
    freed = 0
    for job in jobs:
        paths = [wav for wav, _ in job.waves()]
        if (not paths or not valid_wav(job.target, rate) or job.segments.is_symlink()
                or not all(valid_wav(p, rate) and read_tokens(p.with_suffix(".npz")) is not None
                           for p in paths)):
            continue
        # Remove the aggregate first. If interrupted, the next run rebuilds
        # it from the surviving WAVs and valid tokens, preserving cue timing.
        for path in [job.target, *paths]:
            stat = path.lstat()
            path.unlink()
            if stat.st_nlink == 1:
                freed += stat.st_blocks * 512
    return freed
