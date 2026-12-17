"""Offline pipeline check. This produces a quiet test tone, never speech."""
import numpy as np

from adapter_api import AdapterConfig


class Tone:
    def __init__(self, config):
        self.config = config

    def synthesize(self, text):
        rate = self.config.sample_rate
        seconds = max(0.5, len(text.split()) * 0.1 / self.config.speed)
        t = np.arange(round(rate * seconds)) / rate
        return (0.05 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), rate


def create(config: AdapterConfig):
    if config.device not in ("auto", "cpu") or config.model != "tone-v1":
        raise ValueError("the test tone requires CPU and model tone-v1")
    return Tone(config)
