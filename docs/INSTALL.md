# Install Audio-Star

[Quick start](../README.md#install) · [Profiles](HARDWARE.md) · [Using Audio-Star](USAGE.md)

Run commands from the repository root. Choose one engine to start.
For the tested Linux CUDA launcher go to [Faster-Qwen setup](#faster-qwen-on-the-gtx-1080-ti).
For a CPU start with [Kokoro](../README.md#install).

## Narration engines

| Engine | Best for | Hardware | Default voice |
|---|---|---|---|
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Fast, clear narration; ~330 MB of model weights | CPU or compatible NVIDIA GPU | `af_heart` |
| [Qwen3-TTS 1.7B CustomVoice](https://github.com/QwenLM/Qwen3-TTS) | Quality-first, expressive acting and natural-language style direction | CPU or GPU; optional CPU decoder offload | `Ryan` |
| [Qwen via audio.cpp](#qwen-via-audiocpp) | 1.7B Base Q8_0 v2, one server per book | Linux Vulkan | American literary reference |
| [Fish Audio S2 Pro](https://huggingface.co/fishaudio/s2-pro) | Expressive 4.4B-class model, reference narrator, native 44.1 kHz | Local audio.cpp (Vulkan/CUDA/CPU) | Reference WAV + transcript |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Expressive 2B model, custom/reference voices, native 48 kHz output | CPU or compatible NVIDIA GPU | Reference WAV |
| [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) | An alternative set of natural-sounding voices and conversational prosody | CPU, optional experimental CUDA | `alba` |

Direct Python defaults to Kokoro. The Bash launcher uses the
[promoted profile](ENVIRONMENTS.md) or Faster-Qwen when unset.
All included engines generate audio locally after the initial model and
voice downloads. Try **Qwen3-TTS 1.7B** for expressive dialogue. Quality
varies by voice, text and language. Audition a passage before starting a
long book.

## Install

Use Python **3.11 or 3.12** for a compatible environment. FFmpeg must be on PATH
for M4B or MP3 output (and pitch-preserving speed changes with Pocket/Qwen/Vox/Fish).
On Linux or macOS:

```sh
git clone https://github.com/Kleebz/audio-star.git
cd audio-star
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows, use `py -3.12 -m venv .venv` and
`.venv\Scripts\activate` instead; install FFmpeg with
`winget install ffmpeg` if needed.

### CPU-only (both engines)

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-pocket.txt
```

On macOS install PyTorch from the default PyPI index instead. You can omit either
engine's requirements file if you only want one. No separate espeak-ng install
is needed for the standard English Kokoro setup.

### NVIDIA GPU

Install the PyTorch build recommended for your card from the
[PyTorch installation page](https://pytorch.org/get-started/locally/), then the
engine packages:

```sh
pip install -r requirements.txt -r requirements-pocket.txt
```

**GTX 1080 Ti / Pascal:** current CUDA 13 builds do not support Pascal.
The following legacy CUDA 12.6 build is verified on a GTX 1080 Ti with
driver 580.196.11 and Python 3.12:

```sh
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt -r requirements-pocket.txt
```

See the [PyTorch CUDA 12.6 support notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).
Audio-star's automatic device selection checks that an actual CUDA kernel
can execute before using the GPU for Kokoro. Pocket defaults to CPU; explicitly pass `--device cuda` to try GPU inference.
Pocket GPU synthesis is experimental but has been tested on the GTX 1080 Ti.

### Qwen via audio.cpp

The `audio-cpp` profile runs Qwen3-TTS 1.7B Base offline in English
at natural speed. It uses the bundled American literary narrator, a
private Unix socket and a single Vulkan server per book. The Linux GTX
1080 Ti is the tested configuration. Other Vulkan hardware is experimental.

Use a Python 3.11 or 3.12 environment at `.venv` with the packages in
`requirements-qwen-cpp.txt`, FFmpeg and ffprobe. For a fresh installation
run `.venv/bin/python -m pip install -r requirements-qwen-cpp.txt`.
The renderer uses the separately installed server for synthesis. It
does not require PyTorch or a running service.

1. Place a trusted Linux Vulkan build of [audio.cpp 0.9.8](https://github.com/0xShug0/audio.cpp/releases)
   in `.cache/audiocpp-portable/`, keeping `audiocpp_server` executable and
   its matching libraries together. The tested build reports commit `423d43fc`.
2. Use the [Q8_0 v2 Base GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/blob/d10b30545a7488e023baf7e34833c26a431734d7/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf)
   from snapshot `d10b30545a7488e023baf7e34833c26a431734d7` (about 2.6 GiB).
   The profile looks for that exact local Hugging Face cache entry.
   For other locations set `audiocpp_server` and `qwen_gguf` in the
   `[options]` section of a [private profile](HARDWARE.md), or pass
   `--audiocpp-server` and `--qwen-gguf` for an ordinary render.
   The GGUF checksum must match. The profile never downloads files.
3. Check the installation and run the [isolated restart test](VALIDATION.md).

```sh
./render_book.sh --profile audio-cpp --doctor
./render_book.sh --profile audio-cpp "samples/book_pipeline_smoke.txt" --preflight
./render_book.sh --profile audio-cpp --validate
```

The doctor checks for local files. Preflight reads the weights to verify
SHA-256, fingerprints the server and adjacent GGML libraries and queries
its version. Validation starts the server on the first uncached passage,
interrupts after chapter one, resumes, then verifies the M4B and text files.
A working Vulkan driver and enough free GPU memory are required. The server
reserves a 1,536 MiB margin at model load. This is not continuous monitoring.

The profile uses 450-character passages, seed 342, full reference audio
and its transcript, one thread, 24 kHz mono WAV checkpoints, acoustic checks
and a synchronized 64 kbps M4B. Keep space for segment and chapter WAVs.
Repeat the same command to resume. Changing the backend creates a distinct
cache. Use a separate output directory for another edition of an existing
book. After listening approval, run `python3 environments.py --promote audio-cpp`
to make it the local default. Choose `gtx-1080-ti` for Faster-Qwen. Existing
saved jobs retain their settings. See [versions and rollback](ENVIRONMENTS.md).

### Faster-Qwen on the GTX 1080 Ti

Install FFmpeg including ffprobe. The Qwen environment includes SciPy for
replay, silence and level checks. Full Whisper verification is optional.

```sh
python3.12 -m venv .venv-qwen-fast
.venv-qwen-fast/bin/python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.venv-qwen-fast/bin/python -m pip install -r requirements-qwen-fast.txt
./render_book.sh --fast samples/book_pipeline_smoke.txt --no-offline
```

For [optional transcription](USAGE.md#automatic-text-integrity-audit), use
an existing verifier in `.venv` or create a separate environment. Offline
audits require locally cached Whisper weights.

```sh
python3.12 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
```

Standard Qwen uses different Python packages. For `--no-fast` or legacy
cache migration, install its environment separately.

```sh
python3.12 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.venv-qwen/bin/python -m pip install -r requirements-qwen.txt
```

For a different GPU or CPU-only setup, choose a matching PyTorch build.
CPU-only renders use standard Qwen with `--device cpu --qwen-decoder cpu`.

### Qwen3-TTS (expressive narration)

Qwen uses its own pinned Transformers version. Install it in a **separate
Python 3.12 environment** to avoid dependency conflicts and keep Kokoro/Pocket
working. On this project's GTX 1080 Ti the following legacy build is tested:

```sh
python3.12 -m venv .venv-qwen
source .venv-qwen/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-qwen.txt
```

Use the matching CPU wheels for CPU-only systems, or a compatible PyTorch/CUDA
build for newer GPUs. No FlashAttention is required. Qwen may print a warning
if SoX is absent; it is not needed for the preset-voice synthesis used here.
The 1.7B CustomVoice checkpoint and speech tokenizer download is about 4.3 GB.

Qwen supports full natural-language delivery instructions independently of the
spoken text. Its default direction requests expressive but restrained audiobook
narration, including natural dialogue. Ryan and Aiden are its native English
presets; the other multilingual presets can also speak English.

```sh
# Audition the same dialogue with different voices and acting directions.
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Ryan --format mp3
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Aiden --format mp3
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Ryan --format mp3 --style "Read like a suspense novel: warm relief at first, then quiet unease, with nuanced dialogue."

# Full-precision alternative: GPU speech generation, CPU waveform decoding.
python audiobook.py samples/expressive.txt --engine qwen --preview --voice Ryan --device cuda --qwen-dtype float32 --qwen-decoder cpu --format mp3
```

The 1080 Ti has no native BF16 or tensor cores. Auto precision uses FP16 on
memory-constrained older GPUs, BF16 on Ampere or newer GPUs, and FP32 on CPU.
FP32 GPU generation **was verified on a GTX 1080 Ti** initially by keeping the
separate speech decoder on CPU. The quality launcher now uses
`--qwen-decoder staged`, which checkpoints the generated codec tokens, releases
the talker, and loads the separate speech decoder on the GPU. This retains the
same generation/prompt settings and reference-context trimming. Either pass
can be interrupted and resumed without repeating completed work. The previous
`--qwen-decoder cpu` workflow remains available. Precision is not a
guarantee of better-sounding narration; compare actual results.
Qwen preview names include a short fingerprint of style, precision, decoder
location, text-conditioning mode and speed so different auditions do not
overwrite each other. If a reference voice sounds rushed, audition the Base
incremental text-conditioning mode or use a modest speed adjustment. Qwen,
Pocket and Vox preserve pitch during speed changes using FFmpeg atempo.
Rubber Band was rejected after listening tests revealed robotic artifacts.

### Design your own audiobook narrator

Using the Qwen environment above, generate a brand-new synthetic narrator from a
description. Repeat `--candidate NAME=DESCRIPTION` to compare different voices
without reloading the model.

```sh
python design_voice.py samples/expressive.txt --candidate "warm-british=A warm mature male audiobook narrator, clear British English, natural pacing and nuanced emotions" --device cuda --dtype float32 --qwen-decoder cpu
```

The audition tool saves a lossless WAV, the exact input transcript and a style
description in `out_voice_design/`. Verify that the recording matches the
transcript before using it as a reference.

Qwen VoiceDesign generates a new identity per call, which is not ideal for a
whole book. To reuse a selected synthetic voice, Audio-Star can load the
separate Qwen3-TTS 1.7B Base checkpoint and condition each segment on the same
reference audio/text. Use your own or explicitly consented voice recordings
only; the synthetic candidates generated above are suitable references.
Base reference mode carries the voice and delivery of the recording instead
of accepting a preset speaker or free-form `--style` instruction.

```sh
python audiobook.py book.epub --engine qwen --qwen-reference out_voice_design/warm-british.wav --device cuda --qwen-dtype float32 --qwen-decoder cpu --preview
```

The reference transcript defaults to the same-name `.txt` file; override
with `--qwen-reference-text` if necessary. VoiceDesign and Base are separate
checkpoints (~4.3 GB each); they are loaded in separate runs rather than
occupying VRAM together.

### VoxCPM2 (native 48 kHz)

VoxCPM2 has a different dependency set. Use another isolated Python 3.12
environment (the shown CUDA 12.6 build works on the GTX 1080 Ti):

```sh
python3.12 -m venv .venv-vox
source .venv-vox/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-vox.txt
python design_voice.py samples/expressive.txt --engine vox --candidate "warm-vox=A warm mature male narrator, understated, natural dialogue and suspense" --device cuda --dtype float16
```

The native 48 kHz audition was verified on this GTX 1080 Ti in FP16.
VoxCPM2 is trained in BF16, but Pascal GPUs require a compatible runtime
precision. The FP16 result keeps the full 2B model. To render a book with
a consistent reference voice, pass its WAV using `--voice`; optional
`--style` can steer delivery in addition to the voice identity:

```sh
python audiobook.py book.epub --engine vox --voice out_voice_design/warm-vox.wav --style "Natural audiobook narration, expressive and restrained" --device cuda --vox-dtype float16 --preview --format wav
```

VoxCPM2 detects language automatically, and its native sample rate is preserved
in audiobook chapter caches and output. Prefer WAV for lossless auditions.

For narration with a fixed voice, providing the reference transcript can
improve the clone's cadence and naturalness (continuation conditioning):

```sh
python audiobook.py book.epub --engine vox --voice voices/narrator.wav --vox-reference-text voices/narrator.txt --device cuda --vox-dtype float16
```

Use the same WAV and transcript for Qwen Base, VoxCPM2 and Fish when
comparing them. Store selected references and their exact transcripts in
`voices/`, rather than relying on temporary audition files. The bundled
synthetic reference is tracked; additional personal voice files are ignored.
Vox's audio-only reference mode supports explicit `--style`; transcript
continuation mode instead uses the reference delivery.

### Fish Audio S2 Pro (experimental audiobook backend)

Fish S2 Pro runs through the independent local
[audio.cpp runtime](https://github.com/0xShug0/audio.cpp). The Q8 GGUF model and
portable Vulkan Linux build from release v0.9.8 work on the GTX 1080 Ti. A
portable build avoids CPU instruction-set incompatibilities on older systems.
Download the executable from the official release and the corresponding
[Fish S2 Pro GGUF package](https://huggingface.co/audio-cpp/audio.cpp-gguf).
The model weights are approximately 6.3 GB; they are not distributed with
Audio-Star, and their upstream research/noncommercial license applies.

After installation, Audio-Star can detect the local portable runtime at
`.cache/audiocpp-portable/audiocpp_cli` and a Q8 model already in the Hugging Face
cache (including a custom HF_HOME/HF_HUB_CACHE). Otherwise supply explicit
`--audiocpp` and `--fish-model` paths.

```sh
python audiobook.py book.epub --engine fish --voice path/to/narrator.wav --fish-backend vulkan --continuous-context --preview --format wav
```

The optional `--fish-reference-text` points to the exact transcript of the
reference WAV; otherwise the same-name TXT is used. A fixed seed (342) is used
by default for reproducibility. Fish accepts optional free-form style tags
via `--style`, but the default is natural, unmodified narration. The native
44.1 kHz sample rate is retained, and the codec decodes in bounded windows
to reduce peak VRAM. Completed segments are cached and assembled just like
with the other audiobook engines. The CLI currently loads the local model
per uncached segment; no cloud service is involved.

The first synthesis downloads the corresponding model and voice files to your
Hugging Face cache, plus Kokoro's English linguistic resources if needed.
Subsequent generation uses the cached assets. Pass `--offline` to avoid
Hugging Face network checks after the required model and voice are cached.

## Credits and license

Audio-star is a local audiobook wrapper, not a newly trained speech model.
Credit for speech synthesis goes to [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
by hexgrad, [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai and [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Qwen team, [VoxCPM2](https://github.com/OpenBMB/VoxCPM) by OpenBMB, and [Fish Audio](https://github.com/fishaudio/fish-speech) via [audio.cpp](https://github.com/0xShug0/audio.cpp).
Kokoro uses [Misaki](https://github.com/hexgrad/misaki) and espeak-ng for
pronunciation. Pocket voices and model weights carry their own upstream terms.
The sample book text (*Frankenstein*) is from Project Gutenberg.

Audio-star code is [MIT licensed](../LICENSE).
