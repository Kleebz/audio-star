"""Version 1 of the local waveform adapter contract. Only load trusted code."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import ModuleType
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class AdapterConfig:
    model: str
    voice: str
    language: str
    device: str
    sample_rate: int
    speed: float
    style: str | None
    offline: bool


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]: ...


class CheckedAdapter:
    def __init__(self, backend: Synthesizer, sample_rate: int):
        if not callable(getattr(backend, "synthesize", None)):
            raise ValueError("adapter create(config) must return an object with synthesize(text)")
        self.backend = backend
        self.rate = sample_rate

    def synthesize(self, text):
        result = self.backend.synthesize(text)
        if not isinstance(result, tuple) or len(result) != 2:
            raise ValueError("adapter must return (mono_waveform, sample_rate)")
        waveform, rate = result
        if rate != self.rate:
            raise ValueError(f"adapter returned {rate} Hz, expected {self.rate} Hz")
        audio = np.asarray(waveform)
        if audio.ndim != 1 or audio.dtype.kind != "f" or not audio.size or not np.isfinite(audio).all():
            raise ValueError("adapter must return nonempty, finite, mono floating-point audio")
        if np.max(np.abs(audio)) > 1:
            raise ValueError("normalize adapter output to the range [-1, 1]")
        return audio.astype(np.float32, copy=False)


def load_adapter(path: Path, source: bytes, config: AdapterConfig):
    # Execute exactly the bytes fingerprinted in the render key, even if a
    # stale .pyc exists or the source file changed after preflight.
    module = ModuleType("_audio_star_local_adapter")
    module.__file__ = str(path.resolve())
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, "exec", dont_inherit=True), module.__dict__)
    if not callable(getattr(module, "create", None)):
        raise ValueError(f"{path.name} must define create(config)")
    return CheckedAdapter(module.create(config), config.sample_rate)
