"""Optional local TTS engine adapters. Imports stay lazy for CLI and tests."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path
from importlib.metadata import version

import numpy as np

SAMPLE_RATE = 24000
KOKORO_VOICES = {
    "a": ["af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore",
          "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
          "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
          "am_onyx", "am_puck", "am_santa"],
    "b": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable",
          "bm_george", "bm_lewis"],
}
POCKET_VOICES = ["alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma", "vera", "anna", "charles", "paul", "george", "mary", "jane", "michael", "eve"]
QWEN_VOICES = ["Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee"]
QWEN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
QWEN_BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN_SMALL_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
VOX_MODEL = "openbmb/VoxCPM2"
VOX_SAMPLE_RATE = 48000
FISH_SAMPLE_RATE = 44100
FISH_GGUF_REPO = 'audio-cpp/audio.cpp-gguf'
FISH_GGUF_FILE = 'Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf'
QWEN_STYLE = (
    "Read as a skilled audiobook narrator. Natural, immersive storytelling, expressive but "
    "restrained. Vary intonation, rhythm and emphasis according to the meaning. Give quoted "
    "dialogue emotional life while maintaining a consistent narrator voice. Speak only the supplied text."
)
DEFAULT_VOICES = {"kokoro": "af_heart", "pocket": "alba", "qwen": "Ryan"}


def engine_sample_rate(engine: str) -> int:
    return {"vox": VOX_SAMPLE_RATE, "fish": FISH_SAMPLE_RATE}.get(engine, SAMPLE_RATE)


def resolve_device(engine: str, requested: str) -> str:
    if engine == "pocket" and requested == "auto":
        return "cpu"
    import torch
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        # Recent CUDA builds may omit kernels for legacy Pascal GPUs. Actually
        # exercise a kernel rather than trusting cuda.is_available().
        try:
            torch.ones(1, device="cuda").add_(1).cpu()
            return "cuda"
        except RuntimeError as exc:
            print(f"warning: CUDA kernel unavailable ({exc}); using CPU", file=sys.stderr)
    elif requested == "cuda":
        print("warning: CUDA unavailable; using CPU", file=sys.stderr)
    return "cpu"


def to_numpy(audio) -> np.ndarray:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def tempo_filter(speed: float) -> str:
    # FFmpeg atempo was the better-sounding choice in listening comparisons.
    # Rubber Band produced conspicuous robotic artifacts in narrated speech.
    return f"atempo={speed}"


def tempo(audio: np.ndarray, speed: float, rate: int = SAMPLE_RATE) -> np.ndarray:
    if speed == 1.0:
        return audio
    # Pitch-preserving speed adjustment; do not apply when speed is 1.0.
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(rate),
         "-ac", "1", "-i", "pipe:0", "-af", tempo_filter(speed),
         "-f", "f32le", "pipe:1"],
        input=audio.astype("<f4").tobytes(), capture_output=True, check=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4").copy()


class KokoroEngine:
    def __init__(self, voice: str, language: str, speed: float, device: str):
        import torch
        from kokoro import KPipeline
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.pipe = KPipeline(lang_code=language, repo_id="hexgrad/Kokoro-82M", device=device)
        # Kokoro supports comma-separated voice blends natively.
        self.voice = self.pipe.load_voice(voice)
        self.speed = speed

    def synthesize(self, text: str) -> np.ndarray:
        parts = []
        for _, _, audio in self.pipe(text, voice=self.voice, speed=self.speed):
            if audio is None:
                raise ValueError("Kokoro returned no audio for a text segment")
            parts.append(to_numpy(audio))
        if not parts:
            raise ValueError("Kokoro returned no audio")
        return np.concatenate(parts)


class PocketEngine:
    def __init__(self, voice: str, language: str, speed: float, device: str):
        from pocket_tts import TTSModel
        self.model = TTSModel.load_model(language=language)
        if device == "cuda":
            self.model = self.model.to(device)
        self.state = self.model.get_state_for_audio_prompt(voice)
        self.speed = speed

    def synthesize(self, text: str) -> np.ndarray:
        audio = to_numpy(self.model.generate_audio(self.state, text))
        if self.model.sample_rate != SAMPLE_RATE:
            from scipy.signal import resample_poly
            from math import gcd
            divisor = gcd(self.model.sample_rate, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // divisor, self.model.sample_rate // divisor)
        return tempo(audio, self.speed)


def qwen_precision(device: str, precision: str) -> str:
    """Avoid BF16 on Pascal; allow explicit full precision where memory permits."""
    if precision != "auto":
        return precision
    if device == "cpu":
        return "float32"
    import torch
    major, _ = torch.cuda.get_device_capability()
    if major >= 8:
        return "bfloat16"
    # Pascal lacks native BF16. The 1.7B model plus its speech decoder
    # overflowed a 1080 Ti with ~9 GiB free in FP32. Keep the full model
    # in FP16 when memory is limited and reserve FP32 for larger cards.
    free, _ = torch.cuda.mem_get_info()
    return "float32" if free >= 11 * 1024**3 else "float16"


def qwen_decoder_device(device: str, precision: str, decoder: str) -> str:
    if device == "cpu":
        if decoder in ("cuda", "staged"):
            raise ValueError("CUDA decoder requires CUDA model inference")
        return "cpu"
    if decoder != "auto":
        return decoder
    # The audio codec is separate from the talker. For full precision on
    # constrained cards keep the codec on CPU to reserve VRAM for generation.
    return "cpu" if precision == "float32" else "cuda"


def qwen_model_snapshot(model_id: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(
        model_id, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "speech_tokenizer/*"],
    )


def load_qwen_model(model_id: str, device: str, precision: str = "auto", decoder: str = "auto"):
    """Load a Qwen checkpoint, optionally keeping its separate codec on CPU."""
    import torch
    from qwen_tts import Qwen3TTSModel

    precision = qwen_precision(device, precision)
    decoder = qwen_decoder_device(device, precision, decoder)
    if decoder == "staged":
        raise ValueError("Use the separate staged Qwen renderer for staged decoding")
    if decoder == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    dtype = getattr(torch, precision)
    # A repo ID triggers an upstream API lookup even offline. Resolve a snapshot
    # and load from its local path instead.
    model_path = qwen_model_snapshot(model_id)
    # The upstream speech_tokenizer is a separate wrapper, not a child module.
    # Load on CPU, then move the talker to CUDA if using a split pipeline.
    model = Qwen3TTSModel.from_pretrained(
        model_path, device_map="cpu" if decoder == "cpu" else "cuda:0",
        dtype=dtype, attn_implementation="eager",
    )
    if device == "cuda" and decoder == "cpu":
        model.model.to("cuda:0")
        model.device = model.model.device
        if model.model.speech_tokenizer.model.device.type != "cpu":
            raise RuntimeError("Qwen speech decoder did not stay on CPU")
    return model


class QwenEngine:
    def __init__(self, voice: str, language: str, speed: float, device: str,
                 style: str = QWEN_STYLE, precision: str = "auto", decoder: str = "auto",
                 reference: str | None = None, reference_text: str | None = None,
                 text_mode: str = "full", base_model: str = QWEN_BASE_MODEL):
        self.precision = qwen_precision(device, precision)
        self.decoder = qwen_decoder_device(device, self.precision, decoder)
        self.model = load_qwen_model(base_model if reference else QWEN_MODEL,
                                     device, self.precision, self.decoder)
        self.voice, self.language, self.speed, self.style = voice, language, speed, style
        self.reference_prompt = None
        self.text_mode = text_mode
        if reference:
            import soundfile as sf
            waveform, rate = sf.read(reference, dtype="float32", always_2d=True)
            self.reference_prompt = self.model.create_voice_clone_prompt(
                ref_audio=(waveform.mean(axis=1), rate), ref_text=reference_text,
            )

    def synthesize(self, text: str) -> np.ndarray:
        if self.reference_prompt is not None:
            wavs, sample_rate = self.model.generate_voice_clone(
                text=text, language=self.language, voice_clone_prompt=self.reference_prompt,
                non_streaming_mode=self.text_mode == "full",
            )
        else:
            wavs, sample_rate = self.model.generate_custom_voice(
                text=text, language=self.language, speaker=self.voice, instruct=self.style,
            )
        if len(wavs) != 1:
            raise ValueError("Qwen returned an unexpected number of audio segments")
        return finish_qwen_audio(wavs[0], sample_rate, self.speed)


def finish_qwen_audio(wav, sample_rate: int, speed: float) -> np.ndarray:
    audio = to_numpy(wav)
    if sample_rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd
        divisor = gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, sample_rate // divisor)
    return tempo(audio, speed)


def vox_precision(device: str, precision: str) -> str:
    if precision != "auto":
        return precision
    if device == "cpu":
        return "float32"
    import torch
    return "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"


def load_vox_model(device: str, precision: str):
    """VoxCPM2 2.0.3 has no public dtype argument; override its selector only
    while loading. This leaves the checkpoint and Hugging Face cache intact."""
    from unittest.mock import patch
    from huggingface_hub import snapshot_download
    from voxcpm import VoxCPM
    import torch

    precision = vox_precision(device, precision)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model_path = snapshot_download(
        VOX_MODEL, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
        allow_patterns=["*.safetensors", "*.pth", "*.json", "*.model", "*.txt"],
    )
    print(f"Loading VoxCPM2 on {device} ({precision})...", flush=True)
    with patch("voxcpm.model.voxcpm2.pick_runtime_dtype", return_value=precision):
        return VoxCPM.from_pretrained(model_path, load_denoiser=False, optimize=False, device=device)


class VoxEngine:
    def __init__(self, voice: str, speed: float, device: str, style: str | None,
                 precision: str, reference_text: str | None = None):
        self.model = load_vox_model(device, precision)
        self.reference = voice
        self.speed = speed
        self.style = style
        self.reference_text = reference_text
        if self.model.tts_model.sample_rate != VOX_SAMPLE_RATE:
            raise ValueError("unexpected VoxCPM2 sample rate")

    def synthesize(self, text: str) -> np.ndarray:
        # Reference audio anchors the narrator, while the optional
        # parenthesized description steers delivery, not the spoken text.
        prompt = f"({self.style}){text}" if self.style else text
        # Continuation conditioning matches the audio + transcript mode that
        # performed better in the controlled listening tests.
        reference = ({"prompt_wav_path": self.reference, "prompt_text": self.reference_text}
                     if self.reference_text else {"reference_wav_path": self.reference})
        audio = self.model.generate(text=prompt, **reference,
                                    cfg_value=2.0, inference_timesteps=10, max_len=2048)
        return tempo(to_numpy(audio), self.speed, VOX_SAMPLE_RATE)


def find_fish_runtime(executable: Path | None, model: Path | None) -> tuple[str, str]:
    """Find explicitly supplied or already installed local audio.cpp assets."""
    if executable is None:
        bundled = Path(__file__).parent / ".cache/audiocpp-portable/audiocpp_cli"
        executable = bundled if bundled.is_file() else Path(shutil.which("audiocpp_cli") or "")
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("Fish Audio needs an executable --audiocpp path; see docs/INSTALL.md")
    if model is None:
        hub = Path(os.environ.get("HF_HUB_CACHE",
                    str(Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")))
        repo = hub / "models--audio-cpp--audio.cpp-gguf"
        candidates = sorted((p for p in repo.glob("snapshots/*/" + FISH_GGUF_FILE) if p.is_file()),
                            key=lambda p: p.stat().st_mtime_ns, reverse=True)
        model = candidates[0] if candidates else None
    if model is None or not model.is_file() or model.suffix.lower() != ".gguf":
        raise ValueError("Fish Audio needs a local --fish-model GGUF file; see docs/INSTALL.md")
    # Do not resolve the model's cache symlink: its .gguf extension determines
    # the external runtime's model format.
    return str(executable.resolve()), os.path.abspath(model)


def audio_cpp_version(executable: str) -> str:
    result = subprocess.check_output([executable, "--version"], text=True).strip()
    if not result:
        raise ValueError("audio.cpp did not report its version")
    return result


class FishEngine:
    """Local S2 Pro via the independently installed audio.cpp CLI.

    Each synthesizer call is isolated. Book-level segment caching and atomic
    output remain managed by Audio-Star; a failed CLI call cannot invalidate
    already completed segments.
    """
    def __init__(self, executable: str, model: str, reference: str, reference_text: str,
                 speed: float, backend: str, style: str | None = None, seed: int = 342):
        self.executable = executable
        self.model = model
        self.reference = str(Path(reference).resolve())
        self.reference_text = reference_text
        self.speed = speed
        self.backend = backend
        self.style = style
        self.seed = seed

    def synthesize(self, text: str) -> np.ndarray:
        import soundfile as sf
        prompt = f"[{self.style}] {text}" if self.style else text
        with tempfile.TemporaryDirectory(prefix="audio-star-fish-") as tmp:
            raw = Path(tmp) / "raw.wav"
            cmd = [self.executable, "--task", "clon", "--family", "fish_audio",
                   "--model", self.model, "--backend", self.backend, "--threads", "8",
                   "--text", prompt, "--voice-ref", self.reference,
                   "--reference-text", self.reference_text, "--seed", str(self.seed),
                   "--out", str(raw), "--session-option", "fish_audio.codec_window_frames=32"]
            subprocess.run(cmd, check=True)
            waveform, rate = sf.read(raw, dtype="float32", always_2d=True)
        if rate != FISH_SAMPLE_RATE:
            raise ValueError(f"unexpected Fish sample rate: {rate} Hz")
        return tempo(waveform.mean(axis=1), self.speed, FISH_SAMPLE_RATE)


def load_engine(engine: str, voice: str, language: str, speed: float, device: str,
                style: str | None = None, precision: str = "auto", decoder: str = "auto",
                reference: str | None = None, reference_text: str | None = None,
                text_mode: str = "full", *, base_model: str = QWEN_BASE_MODEL):
    if engine == "qwen":
        return QwenEngine(voice, language, speed, device, style if style is not None else QWEN_STYLE, precision, decoder, reference, reference_text, text_mode, base_model)
    if engine == "vox":
        return VoxEngine(voice, speed, device, style, precision, reference_text)
    cls = {"kokoro": KokoroEngine, "pocket": PocketEngine}[engine]
    return cls(voice, language, speed, device)


def engine_version(engine: str) -> str:
    return version({"kokoro": "kokoro", "pocket": "pocket-tts", "qwen": "qwen-tts", "vox": "voxcpm"}[engine])
