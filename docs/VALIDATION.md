# Validate a profile locally

Use the same profile for all steps. On Windows replace `./render_book.sh`
with `python audiobook.py`. For a fresh setup, install FFmpeg, ffprobe and
the profile's Python dependencies first. Get approval before downloading
weights. When needed, add `--no-offline` to validation for the first run.

```sh
./render_book.sh --profile kokoro-cpu --doctor --json
./render_book.sh --profile kokoro-cpu samples/book_pipeline_smoke.txt --preflight
./render_book.sh --profile kokoro-cpu --validate --json
```

Validation only accepts a profile and test options. It creates a unique
`out/validation/run-*/` directory, uses the bundled sample, interrupts
after writing the first chapter, then resumes in a fresh process. With
staged Qwen, token generation and waveform decoding can already have
finished when the first chapter is assembled.

The check requires an unchanged first chapter WAV, successful FFmpeg export
and full decoding, valid markers, audio digest, synchronized JSON and VTT.
It forces WAV retention and synchronized text for the test. If the profile
has auditing enabled, the report includes its summary. Use `--no-audit` for
a pipeline-only check. A passed export can still have transcription flags.
Listen to the M4B in the run's `book/library` folder.

- `report.json` contains the test outcome, machine and selected runtime
  versions, observed render settings, time and device memory samples. Review
  hardware and package details before sharing. No results are uploaded.
  The same JSON prints to stdout with `--json`. Local paths go to stderr.
- `local.log` and `cache/` may contain private paths or voice details.
  Keep them local. Failed renders return a nonzero exit code. Inspect the
  failed stage in the report and the last lines of the log.
- `realtime_factor` is audio seconds divided by elapsed seconds including
  startup, interruption, restart, export and any audit. Higher is faster.
  `sampled_device_peak_mib` records the highest observed usage for each
  **whole NVIDIA device** at roughly one-second intervals. Other processes
  count too. Short spikes may be missed. An empty mapping means unavailable.

For longer tests, `--validate --repeat 5` repeats the sample as ten chapters
in one book. Inspect the device while it runs and compare peaks across runs.
This catches some memory failures. It does not prove stability on a novel.

For listening checks, render [prose](../samples/narration_prose.txt) and
[dialogue](../samples/model_eval_dialogue.txt) using a real voice profile.

```sh
./render_book.sh --profile kokoro-cpu samples/narration_prose.txt --preview 120 --out out_listen
./render_book.sh --profile kokoro-cpu samples/model_eval_dialogue.txt --preview 120 --out out_listen
```

Check pauses, repeated or missing words, pronunciation, emotional delivery,
level changes and voice consistency. Record the exact command, commit,
profile, model revision and limitations with a sanitized report when
proposing community verification. Run the model-free tests from the root
with `python -m pytest -q` after installing `requirements-dev.txt`.

## Model-free regression tests

The model-free test suite covers text preparation, EPUB reading, paragraph
spacing, pronunciation dictionaries, malformed audio, resumable rendering,
chapter metadata, Qwen style routing and precision/decoder selection:

```sh
pip install -r requirements-dev.txt
pytest tests/ -v
```

The included `samples/demo_bella.mp3` is an original Kokoro sample.
Voice quality should be assessed through previews on your own text.
