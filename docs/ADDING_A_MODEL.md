# Add a local waveform adapter

Use an adapter when an existing engine cannot run the model or hardware.
The adapter only supplies speech. Audio-Star handles source checks, chunking,
interruptions, WAV caching, chapter retakes, optional transcription, encoding,
metadata, chapter markers and synchronized text.

## Run the contract example

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-base.txt
./render_book.sh --profile adapter-example --validate
```

FFmpeg and ffprobe are required. Expect a quiet tone. The example checks the
pipeline without downloads. Skip creating a new environment if a compatible
one already exists.

1. Copy [adapters/example.py](../adapters/example.py) to
   `adapters/local-reader.py` and [the example profile](../profiles/adapter-example.toml)
   to `profiles/private/reader.toml` (use `--profile reader`). Change the adapter path, model revision,
   sample rate, device and environment. Install the engine and base requirements
   into that environment. Keep incompatible runtimes separate.
2. Implement `create(config)`. Import the SDK and load one model here. Return
   an object with `synthesize(text)`. The engine lives across chunks.
   [AdapterConfig](../adapter_api.py) provides model, voice, language, device,
   sample_rate, speed, style and offline. Explicitly reject unsupported settings.
   Respect offline mode. Use a local, licensed or consented voice.
3. Return `(samples, rate_hz)` for the requested text. Supply a nonempty
   one-dimensional array of finite floating-point values in [-1, 1] at the
   declared rate. Convert channels, dtype and sample rate in the adapter.
   The pipeline trims excessive boundary silence, adds pauses and checks for
   silent output. Keep speed natural at 1.0. Avoid speaking prompt instructions.
4. Run the [validation workflow](VALIDATION.md), then listen to prose and
   dialogue. Submit reproducible dependencies, hardware details, tests and
   a sanitized sample report if contributing upstream.

The same adapter can be invoked directly in its Python environment.

```sh
python audiobook.py samples/book_pipeline_smoke.txt --engine adapter \
  --adapter adapters/example.py --adapter-model tone-v1 --adapter-rate 24000 \
  --device cpu --offline --sync-text --library --keep-cache --out out_example
```

**Trust boundary.** An adapter is arbitrary Python code with the user's
permissions. Review it before running it. No discovery or automatic installation
takes place. Preflight reads and fingerprints its bytes. Import happens only
when speech is needed. Install helper packages in the selected environment.

**Cache identity.** The file SHA-256, model identifier, sample rate, device,
voice, language, speed and style participate in the synthesis key. Include
weight revision, runtime version, precision and any external configuration
that affects the waveform in `adapter_model`. Bump it when those change.
Prefer explicit devices over `auto` for portable caches. Never put secrets in
the identifier or store credentials in a profile. Staged tokens, CUDA graphs
and automatic context splitting belong to the built-in Qwen implementation.
An adapter uses ordinary segment and chapter WAV checkpoints.
