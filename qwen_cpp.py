"""Offline Qwen3-TTS Base via a private, book-scoped audio.cpp server."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
REVISION = "d10b30545a7488e023baf7e34833c26a431734d7"
GGUF = "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf"
MODEL_SHA256 = "92641a8022d521efd79a5db45e952589b3f2b781680f9abfcf26f075d37b86c6"
SEED = 342
RATE = 24000
SPEECH_TIMEOUT_SECONDS = 180
RECOVERY_CHUNK_CHARS = 170


def paths(args):
    if sys.platform != "linux":
        raise ValueError("The audio-cpp profile requires Linux and Vulkan.")
    server = args.audiocpp_server or ROOT / ".cache/audiocpp-portable/audiocpp_server"
    if not server.is_file() or not os.access(server, os.X_OK):
        raise ValueError("Missing executable audiocpp_server. See docs/INSTALL.md or set --audiocpp-server.")
    home = Path(os.getenv("HF_HOME", Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"))
    hub = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", home / "hub")))
    model = args.qwen_gguf or hub / "models--audio-cpp--audio.cpp-gguf/snapshots" / REVISION / GGUF
    if not model.is_file() or model.suffix.lower() != ".gguf":
        raise ValueError("Missing Qwen3-TTS 1.7B Base Q8_0 v2 GGUF. See docs/INSTALL.md or set --qwen-gguf.")
    # The snapshot symlink supplies the extension used by the server's loader.
    return server.resolve(), model.absolute()


@lru_cache(maxsize=64)
def _digest(path, stat_key):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(path):
    stat = path.stat()
    return _digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@dataclass(frozen=True)
class Runtime:
    server: Path
    model: Path
    version: str
    files: dict

    def identity(self):
        return dict(version=self.version, files=self.files, revision=REVISION,
                    model_sha256=MODEL_SHA256, seed=SEED, backend="vulkan", threads=1)


def resolve(args):
    """Fingerprint local assets for both ordinary renders and saved job pins."""
    server, model = paths(args)
    if digest(model) != MODEL_SHA256:
        raise ValueError("Qwen GGUF checksum mismatch. Restore the tested 1.7B Base Q8_0 v2 file.")
    files = {server.name: digest(server)}
    for lib in sorted(server.parent.glob("libggml*.so*")):
        if lib.is_file():
            files[lib.name] = digest(lib)
    try:
        version = subprocess.check_output([server, "--version"], text=True, timeout=10,
                                          stderr=subprocess.STDOUT).strip()
    except subprocess.SubprocessError as exc:
        raise ValueError("Cannot query audiocpp_server --version.") from exc
    if not version.startswith("audio.cpp 0.9.8\n") or "vulkan" not in version.lower():
        raise ValueError("Expected audio.cpp 0.9.8 with the Vulkan backend.")
    return Runtime(server, model, version, files)


class _Connection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def request(path, endpoint, body=None):
    conn = _Connection(path, SPEECH_TIMEOUT_SECONDS if body else 2)
    try:
        conn.request("POST" if body else "GET", endpoint, json.dumps(body).encode() if body else None,
                     {"Content-Type": "application/json", "Connection": "close"})
        response = conn.getresponse()
        if response.status != 200:
            # The server may echo submitted book text in an error.
            raise ValueError(f"audio.cpp {endpoint} returned HTTP {response.status}")
        return response.read()
    except http.client.HTTPException as exc:
        raise RuntimeError("Lost connection to the local audio.cpp server.") from exc
    finally:
        conn.close()


class QwenCpp:
    """Start only on an uncached passage. Release the GPU before verification."""

    def __init__(self, runtime, reference, transcript):
        self.runtime = runtime
        self.reference = str(reference.resolve())
        self.transcript = transcript
        self.process = None
        self.directory = None

    def start(self):
        self.directory = tempfile.TemporaryDirectory(prefix="audio-star-")
        folder = Path(self.directory.name)
        self.socket = folder / "voice.sock"
        command = [str(self.runtime.server), "--host", "unix:" + str(self.socket), "--no-ui",
                   "--model", str(self.runtime.model), "--model-id", "base", "--family", "qwen3_tts",
                   "--task", "tts", "--mode", "offline", "--backend", "vulkan", "--threads", "1",
                   "--idle-unload-ms", "0", "--min-free-memory-mb", "1536", "--max-loaded-models", "1"]
        # Run the Linux parent-death setup in a fresh interpreter, never in a
        # preexec_fn in the possibly multithreaded rendering process.
        self.process = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), str(os.getpid()), *command],
            cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=dict(os.environ, OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1"))
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"audio.cpp exited ({self.process.returncode}). Check Vulkan, the GGUF and free VRAM.")
            try:
                request(self.socket, "/health")
                return
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(.1)
        raise TimeoutError("Timed out starting the local audio.cpp server.")

    def synthesize(self, text):
        if self.process is None:
            self.start()
        body = dict(model="base", input=text, response_format="wav", voice_ref=self.reference,
                    reference_text=self.transcript,
                    options=dict(language="en", seed=SEED, x_vector_only_mode=False))
        try:
            return self._speech(body)
        except TimeoutError:
            print("audio.cpp speech request timed out. Restarting the server and retrying this passage once.",
                  flush=True)
            self.close()
            self.start()
            try:
                return self._speech(body)
            except TimeoutError:
                return self._recover_passage(body)

    def _recover_passage(self, body):
        import numpy as np
        from narration import clean_audio, prepare_chunks

        text = body["input"]
        parts = prepare_chunks(text, RECOVERY_CHUNK_CHARS, continuous_context=True)
        if len(parts) < 2 or [word for part in parts for word in part.text.split()] != text.split():
            raise TimeoutError("audio.cpp speech request timed out again after one retry.")
        print(f"audio.cpp timed out again. Rendering this passage in {len(parts)} shorter pieces.", flush=True)
        self.close()
        self.start()
        audio = []
        for index, part in enumerate(parts, 1):
            try:
                audio.append(clean_audio(self._speech({**body, "input": part.text}), RATE))
            except TimeoutError as exc:
                raise TimeoutError(f"audio.cpp timed out on piece {index}/{len(parts)} of the passage.") from exc
            if index < len(parts):
                audio.append(np.zeros(round(RATE * part.pause), dtype=np.float32))
        return np.concatenate(audio)

    def _speech(self, body):
        import soundfile as sf

        data = request(self.socket, "/v1/audio/speech", body)
        # libsndfile can decode a truncated WAV as shorter, valid speech.
        if data[:4] != b"RIFF" or int.from_bytes(data[4:8], "little") + 8 != len(data):
            raise ValueError("Incomplete or invalid WAV from audio.cpp.")
        with sf.SoundFile(io.BytesIO(data)) as wav:
            if wav.format != "WAV" or wav.channels != 1 or wav.samplerate != RATE:
                raise ValueError("audio.cpp must return a mono 24 kHz WAV.")
            return wav.read(dtype="float32")

    def close(self):
        try:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            try:
                if self.directory is not None:
                    self.directory.cleanup()
            finally:
                self.directory = None
                self.process = None


if __name__ == "__main__":
    # Keep the server from holding VRAM if a worker is killed mid-request.
    import ctypes
    import signal

    parent = int(sys.argv[1])
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        raise SystemExit("Cannot attach audio.cpp to its renderer.")
    os.execv(sys.argv[2], sys.argv[2:])
