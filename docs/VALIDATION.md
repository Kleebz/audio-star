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
It forces WAV retention and synchronized text for the test. The report includes the
profile’s audio check or speech audit summary. Use `--no-audit` to skip
Whisper. Separately enabled audio checks still run. A passed export can still have transcription flags.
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

## Isolated timing and listening trials

Run from the repository root. The model-free check creates three fresh
two-chapter jobs, interrupts each once and verifies the original chapter,
export and synchronized text. It never talks to the desktop queue or SSD.

~~~sh
.venv/bin/python benchmark.py smoke --repeat 3
~~~

Each invocation prints its own directory under **out/benchmarks/**.
Keep its report, local logs, manifests, telemetry and listening copies
private. A failed run preserves the evidence and stops. Archive mode can
recompute GPU board energy from the original December pilot JSON and
six-column monitor files without starting any models. When the pilot's
`aud/` cache is available, the archive check also rebuilds the five controls
for standard and fast. It reuses only transcripts matching the exact audio
and verifier cache key, and checks for replays independently. A null
recognition result means no matching saved transcript was found.

~~~sh
.venv/bin/python benchmark.py archive --archive ".cache/perf-20261212"
~~~

### Before any live run

Use an idle system under supervision. Record room temperature when
known. The December 20 trials used an open case with the original CPU
cooler. Leave the glass off. When a ventilated cover is installed,
record mesh or honeycomb. Compare both runtimes with the same panel.
There is no fan or power control.

The local Linux supervisor reads AMD k10temp Tctl and NVIDIA GPU 0.
It waits up to one minute for three consecutive readings at or below
66°C CPU, 62°C GPU and 15% GPU use. During a run it checks about twice
per second and stops the entire worker group on any of these conditions.

- CPU Tctl reaches 89°C on one sample, remains at or above 85°C for
  three seconds, or enters that range three times in 60 seconds.
- GPU reaches 80°C, reports thermal throttling or has less than 768 MiB
  free. Model loading and pairing require additional headroom.
- A required sensor fails, the worker fails or the time limit is reached.

The CPU thresholds are local experiment settings. Keep them separate
from the processor rating. A sampled monitor can miss brief spikes.
The [Linux sensor documentation](https://docs.kernel.org/hwmon/k10temp.html)
explains the difference between Tctl and die temperature.
The monitor records each hot interval from the first high reading to
the last high reading and records the next lower reading separately.
If the worker ends hot, the monitor observes cooling for up to 20 more
samples without restarting the worker. Post-run readings are separate
from model timing and energy. Stop and review any trip before continuing.

All live model trials, including a CPU audit, require
`--supervised` and `--panel`. A lock prevents concurrent benchmarks.
Keep the desktop queue idle separately. Unavailable optional readings are
null. Integrated power includes startup and covers the entire GPU board
during the sampled window. Desktop activity contributes to that total.

### After cooling is confirmed

1. Compare language detection first. Use existing **prose then dialogue**
   WAVs from the same take. The audit adds a joined clip longer than 30 s,
   an intentional missing passage and a duplicated passage. It uses local
   large-v3, beam 3, identical boundaries and replay checks. The first
   transcription warms each model. Fresh measurements bypass transcript
   reuse. Inspect the individual reports for missed controls, false flags and
   rare words. The report flags missed controls, other clips needing
   review, and absence of an independent replay detection. A completed
   measurement does not grant quality approval. Timings exclude file I/O
   and replay checks. A CPU pilot can
   use `--audit-device cpu` with one verifier thread.

~~~sh
.venv/bin/python benchmark.py audit --clips "prose.wav" "dialogue.wav" \
  --repeat 3 --panel open --supervised
~~~

2. Compare standard and fast in their existing, separate environments,
   with a cooldown between invocations. Both use the bundled literary
   reference, seed 342, FP32 CUDA, natural pace, full text and the same two
   samples. The first take warms each stage. Further takes supply median and
   range. The worker releases the talker before loading the decoder. It times
   preparation of WAVs and validated 64 kbps chaptered M4B exports separately.
   These are component tests. They exclude a full book import, speech audit
   and delivery. Use `--room-c` when known, and `--runtime` for a compatible
   alternate Python. Run with `--extended` only after both short runs pass.

~~~sh
.venv/bin/python benchmark.py standard --panel open --supervised
.venv/bin/python benchmark.py fast --panel open --supervised
~~~

3. For the GPU Whisper comparison, provide the original saved prose and
   dialogue clips and one warm take directory from each unextended Qwen
   run. Substitute the real directory names in the command below. The
   worker compares standard English transcription with groups of four
   then eight. All use large-v3, beam 3, timestamps, no VAD, one CPU thread,
   no CPU fallback and a separate warm-up. It tracks offsets for short
   clips, routes the long clip through standard Whisper and checks each
   transcript and review rating against the first standard pass. Compare
   short-only time separately from total time with replay checks.

~~~sh
.venv/bin/python benchmark.py whisper --panel open --supervised --repeat 2 \
  --clips "prose.wav" "dialogue.wav" \
  --takes "out/benchmarks/standard-EXAMPLE/1" "out/benchmarks/fast-EXAMPLE/1"
~~~

4. Only after stable singles with headroom, run the experimental standard
   pair check. It measures generation on two inputs and decoding on identical
   saved individual codes separately. Each pair needs at least 1.5 GiB free
   plus the stage's peak allocation above current use. This includes
   previous pairs on repeat trials. The worker records the free and required
   memory and stops before attempting a pair with insufficient space.
   Check `partial_trials` in the failed report. A generation stop also
   skips the later decoding stage. When reached, that stage checks waveform
   count, lengths and correlation (at least 0.99 per item). The worker
   saves per-item tokens, WAVs and raw over-range counts.
   Paired generation can change sampling. Check the text order and endings
   against the manifests by ear. Require separate interruption and retry
   validation before any production batching. No group larger than two is enabled.

~~~sh
.venv/bin/python benchmark.py pairs --repeat 1 --panel open --supervised
~~~

### Blind review without loading a model

Use the two take directories printed by your comparison runs, appending
the same warm trial number to each path. For the archived pilot use the
`base` and `fast` subdirectories created by the archive control check.

~~~sh
.venv/bin/python benchmark.py blind --takes "out/benchmarks/standard-EXAMPLE/1" "out/benchmarks/fast-EXAMPLE/1"
~~~

The helper checks that the passages match and randomizes A and B independently
for each passage. It copies the original PCM without identifying metadata.
Open `listen/review.md` in the new directory. Score pace, expression,
pronunciation, voice consistency and transitions before opening the
separate `key.json`. Log omissions and repeats confirmed by ear
separately from ASR disagreements. Advance only promising candidates to a
representative chapter, then a full book only on explicit request. Keep the
approved default until the listener accepts the quality and sustained cost.

Optional Whisper audits detect language automatically. For known English
only, an explicit `--audit --audit-language en` uses separate transcription
keys. Omit the language flag for uncertain or mixed-language books.
