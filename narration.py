"""Text preparation and resumable, paragraph-aware audio assembly."""
from __future__ import annotations

import hashlib
import json
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class Chunk:
    text: str
    pause: float
    source_text: str | None = None


# Avoid splitting common abbreviations, decimal numbers and initials.
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|[A-Z])\.$", re.I)
_SENTENCE_END = re.compile(r'[.!?…]+["”’\')\]]*(?=\s+|$)|[。！？]')


def sentences(text: str) -> list[str]:
    result = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        before = text[start:match.end()]
        if _ABBREVIATION.search(before):
            continue
        if before.strip():
            result.append(before.strip())
        start = match.end()
    if text[start:].strip():
        result.append(text[start:].strip())
    return result


def preview_excerpt(text: str, word_limit: int) -> str:
    """Choose a natural ending near the requested size without losing formatting.

    Prefer the last complete sentence within the limit. If that would make a
    very short preview (such as only a chapter heading), allow the next
    sentence to finish within a modest word budget. Fall back to the word
    boundary for punctuation-free text or very long sentences.
    """
    if word_limit < 1:
        raise ValueError("preview word limit must be positive")
    words = list(re.finditer(r"\S+", text))
    if len(words) <= word_limit:
        return text
    cutoff = words[word_limit - 1].end()
    last = 0
    start = 0
    for match in _SENTENCE_END.finditer(text):
        before = text[start:match.end()]
        if _ABBREVIATION.search(before):
            continue
        end = match.end()
        start = end
        if end <= cutoff:
            last = end
        else:
            if last and len(text[:last].split()) >= word_limit * .65:
                return text[:last].rstrip()
            if len(text[:end].split()) <= word_limit + max(5, round(word_limit * .25)):
                return text[:end].rstrip()
            break
    if last and len(text[:last].split()) >= word_limit * .65:
        return text[:last].rstrip()
    return text[:cutoff].rstrip()


def _split_long(text: str, limit: int) -> list[str]:
    parts = []
    while len(text) > limit:
        # Prefer a clause boundary, then a word boundary. Never drop words.
        matches = list(re.finditer(r"[,;:—]\s+", text[:limit+1]))
        cut = matches[-1].end() if matches and matches[-1].end() >= limit // 2 else 0
        if not cut:
            cut = text.rfind(" ", 0, limit+1)
        if cut <= 0:
            cut = limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def prepare_chunks(text: str, limit: int = 320, paragraph_pause: float = .45,
                   sentence_pause: float = .15, preserve_lines: bool = False,
                   continuous_context: bool = False) -> list[Chunk]:
    """Group complete sentences, optionally retaining adjacent paragraphs in one request."""
    if limit < 32:
        raise ValueError("chunk limit must be at least 32 characters")
    result = []
    for paragraph in re.split(r"\n+" if preserve_lines else r"\n\s*\n", text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        paragraph_chunks = []
        current = ""
        for sentence in sentences(paragraph):
            for piece in _split_long(sentence, limit):
                if current and len(current) + 1 + len(piece) > limit:
                    paragraph_chunks.append(Chunk(current, sentence_pause))
                    current = ""
                current = f"{current} {piece}".strip()
        if current:
            paragraph_chunks.append(Chunk(current, paragraph_pause))
        # The expressive models can use context from adjacent short paragraphs,
        # including dialogue transitions and the opening chapter heading.
        # Keep the actual newline boundary in the text for model-driven pauses.
        if continuous_context and result and paragraph_chunks:
            previous, following = result[-1], paragraph_chunks[0]
            separator = "\n" if preserve_lines else "\n\n"
            if len(previous.text) + len(separator) + len(following.text) <= limit:
                result[-1] = Chunk(previous.text + separator + following.text, following.pause)
                paragraph_chunks = paragraph_chunks[1:]
        result.extend(paragraph_chunks)
    if result:
        result[-1] = Chunk(result[-1].text, paragraph_pause)
    return result


def load_pronunciations(path: Path) -> dict[str, str]:
    replacements = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(replacements, dict) or not all(
            isinstance(k, str) and k and isinstance(v, str) and v.strip()
            for k, v in replacements.items()):
        raise ValueError("expected a JSON object mapping nonempty strings to nonempty strings")
    return replacements


def apply_pronunciations(text: str, replacements: dict[str, str]) -> str:
    """Replace whole words/phrases, without rewriting the source or chaining rules."""
    if not replacements:
        return text
    keys = sorted(replacements, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, keys)) + r")(?!\w)")
    return pattern.sub(lambda match: replacements[match.group()], text)


def narration_chunks(text: str, replacements: dict[str, str], limit: int,
                     paragraph_pause: float, sentence_pause: float,
                     preserve_lines: bool = False, continuous_context: bool = False) -> list[Chunk]:
    """Keep the original words attached to the rendered audio, even for overrides."""
    chunks = prepare_chunks(text, limit, paragraph_pause, sentence_pause,
                            preserve_lines, continuous_context)
    if not replacements:
        return chunks
    result = []
    for chunk in chunks:
        spoken = apply_pronunciations(chunk.text, replacements)
        if len(spoken) > limit:
            # Re-split the original span so the spoken and source text remain
            # paired. A single exceptionally long replacement is not safe.
            if len(chunk.text) <= 32:
                raise ValueError("pronunciation override exceeds the segment length limit")
            smaller = max(32, min(limit - 1, len(chunk.text) * limit // len(spoken) - 1))
            if smaller >= limit:
                raise ValueError("pronunciation override exceeds the segment length limit")
            sub = narration_chunks(chunk.text, replacements, smaller, chunk.pause,
                                   sentence_pause, preserve_lines, continuous_context)
            result.extend(sub)
        else:
            result.append(Chunk(spoken, chunk.pause, chunk.text if spoken != chunk.text else None))
    return result


def clean_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim excessive boundary silence, preserve internal pauses and soften joins."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("engine returned empty or non-finite audio")
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-5:
        raise ValueError("engine returned silent audio")
    # Relative threshold with a quiet floor; use 10 ms RMS windows to avoid
    # treating individual waveform zero crossings as silence.
    frame = max(1, sample_rate // 100)
    padded = np.pad(audio, (0, (-len(audio)) % frame))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame) ** 2, axis=1))
    voiced = np.flatnonzero(rms > max(0.0005, peak * .012))
    if not voiced.size:
        raise ValueError("engine returned no audible speech")
    start = max(0, (voiced[0] - 3) * frame)
    end = min(len(audio), (voiced[-1] + 5) * frame)
    audio = audio[start:end].copy()
    # Prevent clipped PCM without amplifying naturally quiet speech.
    peak = float(np.max(np.abs(audio)))
    if peak > .98:
        audio *= .98 / peak
    fade = min(sample_rate // 200, len(audio) // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        audio[:fade] *= ramp
        audio[-fade:] *= ramp[::-1]
    return audio


def cache_key(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def valid_wav(path: Path, rate: int) -> bool:
    try:
        # libsndfile can report a shorter duration for a truncated file.
        # Verify that the PCM data actually matches the header.
        with wave.open(str(path), "rb") as handle:
            if handle.getframerate() != rate or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
                return False
            count = handle.getnframes()
        return count > 0 and path.stat().st_size >= count * 2 + 44
    except (OSError, EOFError, wave.Error):
        return False


def atomic_wav(path: Path, audio, rate: int) -> None:
    tmp = path.with_suffix(".partial.wav")
    sf.write(tmp, audio, rate, subtype="PCM_16")
    tmp.replace(path)


def segment_cache_path(cache: Path, index: int, chunk: Chunk) -> Path:
    return cache / f"{index:05d}-{cache_key({'text': chunk.text})}.wav"


def chapter_audit_entries(chunks: list[Chunk], target: Path, cache: Path,
                          rate: int, title: str, *, paths: list[Path] | None = None) -> list[dict]:
    """Describe the exact synthesized segments and their chapter-relative times."""
    if paths is None:
        paths = [segment_cache_path(cache, index, chunk) for index, chunk in enumerate(chunks)]
    if not all(valid_wav(path, rate) for path in paths):
        # A completed cached chapter may outlive its individual segments.
        return [{"chapter": title, "segment": None, "start_seconds": 0,
                 "duration_seconds": sf.info(target).duration,
                 "audio": str(target.resolve()), "expected": "\n\n".join(c.text for c in chunks),
                 "source_text": "\n\n".join(c.source_text or c.text for c in chunks)}]
    entries = []
    frames = 0
    for index, (path, chunk) in enumerate(zip(paths, chunks)):
        audio_frames = sf.info(path).frames
        entries.append({"chapter": title, "segment": index + 1,
                        "start_seconds": frames / rate, "duration_seconds": audio_frames / rate,
                        "audio": str(path.resolve()), "expected": chunk.text,
                        "source_text": chunk.source_text or chunk.text})
        frames += audio_frames + round(rate * chunk.pause)
    return entries


def render_chapter(engine, chunks: list[Chunk], target: Path, cache: Path,
                   rate: int, on_progress=lambda done, total, cached: None,
                   *, paths: list[Path] | None = None) -> float:
    """Resume individual chunks and stream them into a chapter WAV."""
    if not chunks:
        raise ValueError("chapter contains no speakable text")
    if valid_wav(target, rate):
        return sf.info(target).duration
    cache.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial.wav")
    frames = 0
    with sf.SoundFile(tmp, "w", samplerate=rate, channels=1, subtype="PCM_16") as output:
        for index, chunk in enumerate(chunks):
            path = paths[index] if paths is not None else segment_cache_path(cache, index, chunk)
            cached = valid_wav(path, rate)
            if not cached:
                audio = clean_audio(engine.synthesize(chunk.text), rate)
                atomic_wav(path, audio, rate)
            audio, _ = sf.read(path, dtype="float32")
            output.write(audio)
            padding = np.zeros(round(rate * chunk.pause), dtype=np.float32)
            output.write(padding)
            frames += len(audio) + len(padding)
            on_progress(index + 1, len(chunks), cached)
    tmp.replace(target)
    return frames / rate
