# Audio-Star implementation plan

Updated December 21, 2026. Keep Faster-Qwen 1.7B available for rollback. New launcher and
built-in Qwen jobs use acoustic checks by default. Whisper transcription
is optional during rendering and available on a finished M4B with its
sync JSON. Existing pins preserve their original verification settings.
See [checking a finished book](docs/USAGE.md#check-an-already-delivered-book).
See the [results and decisions](#results-and-next-decision).

The subsequent [audio.cpp study](BENCHMARKS.md#labeled-chapter-comparison--december-21-2026)
led to the [Linux Vulkan profile](docs/INSTALL.md#qwen-via-audiocpp).
The maintainer promoted `audio-cpp` for new workstation renders, named jobs
and desktop imports. It uses the shared WAV checkpoint and publication
workflow. Saved jobs keep their original settings. Defer narrator scoring, additional
noise detection and automated repair pending evidence from listening.

The desktop workflow lives in the sibling audio-star-to-library app. See [managed jobs](docs/ENVIRONMENTS.md),
[guarded comparisons](docs/VALIDATION.md#isolated-timing-and-listening-trials)
and [findings](BENCHMARKS.md#open-panel-follow-up--december-20-2026).

**First milestone** — A listener can start ten books, request a pause during
book three and leave the app to finish it. The first three books reach the
media library. Book four waits. Restarting the app preserves both delivered
books and partial work.

Use this order as a starting point. Each phase has an outcome to test.
Change the design, split a phase or stop an experiment when the evidence
warrants it. Record what changed and why. Keep the [earlier decisions and
trials](IMPLEMENTATION_HISTORY.md) and [local benchmarks](BENCHMARKS.md)
available for comparison.

## What to preserve

- Keep the usual command and desktop workflow simple. The local baseline is
  Faster-Qwen 0.5.4, Qwen3-TTS 1.7B Base, the approved American literary
  narrator, full text, natural pace and staged FP32 CUDA. Preserve local
  acoustic checks, optional transcription, chaptered 64 kbps M4B, synchronized JSON and WebVTT.
- Keep rendering offline and sequential. Leave finished editions, private
  voices, original inputs and unrelated caches alone. Deleting original
  downloads requires a separate user decision.
- Audio-Star owns rendering, checkpoints and local export validation. The
  companion app, `audio-star-to-library`, owns the desktop queue, delivery,
  SSD verification and temporary job cleanup. Keep server credentials and
  delivery code out of the renderer.

## 1. Deliver each finished book before rendering the next

The app now invokes the [batch worker](batch_render.py) for each input
after queue-wide preflight. It saves each completion and verifies the
receiver response before moving on. [Local publication](render_output.py)
and the desktop transfer remain separate.

- [x] Reproduce that pause with a three-book fixture and a mock receiver.
  Include a queue created by the existing app.
- [x] Keep whole-folder preflight, ordering, collision checks and source
  snapshots. Use one worker per planned book and a saved
  result for the handoff. Keep progress text separate from delivery decisions.
- [x] Save each local completion before delivery. On restart, reconcile the
  queue with validated exports and batch reports, including locally skipped
  books. Distinguish an existing server folder from a verified delivery.
- [x] Reuse the receiver's drive identity check, file manifest, SHA-256
  verification and atomic publication. Save confirmation before reclaiming
  that book's temporary files. Keep audit warnings visible in the summary.
- [x] On a transfer failure, preserve the export and pause before starting
  another render. Retry delivery first. If confirmation was lost, verify
  the existing files and refuse to overwrite conflicting content.

**Done when** the first book is verified on the test destination before
the second starts. Interruptions before transfer, during upload and after
publication recover without duplicate copies, lost files or new synthesis.

## 2. Give the listener control over stopping

- [x] Keep **Pause now** for immediate checkpoint recovery. Add **Finish
  current book and pause** to the desktop app. Persist the request, show it
  in progress and let the listener cancel it before the boundary.
- [x] Finish the current book's remaining stages and verify delivery, then
  stop before starting the next book. Handle a request during transfer,
  between books, on the final book and when rendering or delivery fails.
- [x] Offer **Send finished books only** on a paused job. Review completed,
  partial and pending counts first. This action must never start synthesis.
- [x] Keep resume and discard separate. Show what would be removed before
  resetting a partial book or clearing the private job. Protect undelivered
  exports. Preserve original inputs, server files and ordinary CLI caches.

**Done when** a three-book test can stop after book two, survive a reboot,
and resume at book three. An immediate pause midway through book two can
send book one and retain book two's checkpoints without loading a model.

## 3. Preserve the environment used for each book

Start with [existing profiles](docs/HARDWARE.md), cache keys and the app's
saved settings. Introduce a registry only if those mechanisms fall short.

- [x] Inventory the actual software and model revisions used. Record a
  reproducible environment for new batches and individual books, including
  interpreter, runtime packages, code compatibility, model revision, device,
  precision, narrator and transcript fingerprints, text mode and chunking.
  Keep private details local. Record audit and export settings separately.
- [x] Resolve the environment once for a batch. Reuse it for continuation,
  repair and queued books even if the default changes. Retain a lightweight
  receipt after temporary cleanup. A receipt alone cannot recreate discarded
  chapter checkpoints. Explain what remains repairable.
- [x] Preserve legacy resumes. Test mixed CPU/GPU caches, earlier streaming
  jobs and compacted tokens. If the original environment cannot be identified
  or restored, explain the mismatch before generating anything.
- [x] Keep production, candidate and previous environments side by side.
  Share immutable assets where practical. Protect versions referenced by
  active or paused jobs. Require explicit promotion, support rollback and
  write alternate editions to separate destinations.

**Done when** changing the default between pause and resume leaves the old
batch on its original runtime. A new book can use the candidate, and rolling
back requires no cache deletion. An audit-only change reuses narration.

## 4. Establish a repeatable comparison

Extend [compare_models.py](compare_models.py) and
[validate_profile.py](validate_profile.py) where useful. An isolated comparison
can proceed earlier if it needs no production changes.

- [x] Use separate environments, output, transcript caches and render caches.
  Never reuse the desktop queue or send benchmark files to the media server.
  Run one workload at a time. No package upgrades in the active environment.
- [x] Provide short trials with [prose](samples/narration_prose.txt) and
  [dialogue](samples/expressive.txt). Add [pronunciation](samples/pronunciation.txt),
  long passages and [interruption recovery](samples/book_pipeline_smoke.txt).
  Reserve a full book for an explicitly requested validation.
- [x] Configure matching voice, text, precision, pace and conditioning where
  supported. Record differences, seed and versions. Separate startup, token
  generation, decoding, assembly, audit and export. Support repeated trials
  with median and range, minutes per audio hour, elapsed time for identical
  text, peak VRAM, failures and restored work.
- [x] Record CPU Tctl and GPU temperature separately for supervised trials,
  room temperature if known, panel position, clocks, fan speed, throttling,
  GPU power and GPU watt-hours per audio hour. Label unavailable readings.
  Compare equivalent stages after cooldown. Never infer whole-PC power from
  GPU readings or assign an aggregate temperature to a specific component.
- [x] Establish cooling and stop conditions before sustained tests. The
  current case is open. Leave the glass off. Record the planned mesh or
  honeycomb panel separately when fitted. Use the same panel configuration
  for both runtimes and keep thermal guards in place. Leave fan control,
  power limits and continuous monitoring outside the rendering workflow.

**Done when** a baseline can be repeated without touching a production job.
Blind listening covers pacing, expression, pronunciation, voice consistency
and transitions. Track confirmed omissions and repetitions separately from
recognition disagreements.

## 5. Run experiments in order of cost and risk

| Priority | Question | Evidence needed to proceed |
| --- | --- | --- |
| 1 | Can English audits skip repeated language detection? | Compare automatic detection with explicit English on identical saved clips. Keep Whisper large-v3, beam 3, replay checks and segment boundaries fixed. Separate transcript keys. Check omissions, repeats, false alarms, uncommon words and clips over 30 seconds. Retain automatic detection for uncertain or mixed-language input. |
| 2 | Does Faster-Qwen change sustained heat or energy use? | Compare standard and fast 1.7B one passage at a time under matched settings. Account for different launcher text modes. Compare delivery, sustained speed and energy for the same text. |
| 3 | Can Whisper verify short clips in groups? | Keep time boundaries, beam size, replay detection and long-clip fallback. Compare ratings and timings on the same audio for groups of one, four and eight. |
| 4 | Can standard Qwen process pairs within 11 GiB? | Investigate the recalled crash or out-of-memory failure first. Earlier single-book memory failures are documented, but their link to batching is unconfirmed. Test generation and waveform decoding separately, starting with one passage, then two only with headroom. Stop on instability. Verify per-passage ordering, clipping, retries and resume before trying larger groups. |
| 5 | Is an upstream release worth adopting? | Test official releases when available. Require downloadable weights, local compatibility and a maintained runtime. Treat new Qwen voices and batch support as candidates. Avoid maintaining a Faster-Qwen fork. |

**Decision** — Record results, listening feedback and a keep, reject or defer
decision. Compare total book time at acceptable quality and sustained load.
A faster individual stage alone does not justify switching. Keep the approved
default until the listener accepts a change.

### Results and next decision

See the [open-panel results](BENCHMARKS.md#open-panel-follow-up--december-20-2026).
The case was open with the original cooler. After an initial stop at
87°C CPU Tctl, the [supervisor](docs/VALIDATION.md#before-any-live-run)
began distinguishing brief excursions from sustained or repeated heat.
The resumed comparisons recorded one brief excursion to 85.5°C.
Keep the glass off for comparable trials. Stop on any guard and review
the measurements before continuing.

- [x] Compare English with automatic detection using saved clips. Explicit
  English cut median clean-clip transcription by 18%. All 15 ratings
  agreed. Keep the independent replay check and default automatic detection.
- [x] Measure matched full-text 1.7B runs. Faster-Qwen reduced warm stage
  time by 56% and GPU energy per audio hour by 37%. Both warm repeats had
  identical speech codes between runtimes. Longer thermal validation and
  listener feedback remain open.
- [x] Compare standard English GPU Whisper to groups of four and eight.
  Median checks took 24.80, 10.63 and 9.80 s respectively. All 36 batched
  ratings matched. The eight-clip mode used 2,414 MiB more peak device
  memory than four. In the [longer trials](BENCHMARKS.md#one-minute-whisper-trials--december-21-2026),
  two and three completed. Four stopped at the CPU guard. Keep batching
  experimental.
- [x] Test standard Qwen generation within measured headroom. One pair
  took 43.52 s against 64.53 s individually. The next pair failed its
  reserve check by 357 MiB. Stop there. Paired decoding has synthetic
  coverage only. Even the successful pair was slower than Faster-Qwen
  on the same text. Reject paired generation for this setup.
- [x] Record the decision. Keep the current voice, 1.7B runtime, automatic
  language selection, sequential processing and independent replay check.
  No retrospective regeneration is scheduled.

### Optional transcription

The five retained reports had 163 review flags among 9,475 passages.
No confirmed correction attributable to those flags was found in the
available repair records. A mismatch can still indicate a real defect.
Keep replay detection, silence and level warnings, file validation and
verified delivery. Use full Whisper for word comparisons on request.
Keep both paths offline. A separate diagnostic can check a delivered
book without requiring its source or retained checkpoints.

Before promoting any batching change, collect listening feedback and
validate accuracy and sustained cost on representative material.
No live retries or full-book tests are scheduled.

## Release checks and later work

The renderer passed 269 tests. The companion passed 36 using temporary
books and a mock destination. No production server or personal book was
used for these checks.

- The ten-book fixture verified three deliveries and left seven pending
  after a finish request on book three. Separate tests cover a render
  failure and a broken upload with a pending request. Resume retries
  only that book before pausing.
- Two isolated tone profiles produced distinct editions. A named job kept
  its original settings after promotion. Chapter preview and rollback left
  both published files unchanged.
- The archived control check recovered matching automatic transcripts and
  found the inserted omissions and replays. A randomized listening set
  preserved the original PCM of all four takes. Listener scoring is pending.

- [x] For each implementation, run the relevant isolated tests and
  `.venv/bin/python -m pytest -q` from Audio-Star. For companion changes,
  also run its unittest suite with a mock destination. Test interrupted
  recovery, missing storage, conflicting editions and legacy queues.
- [x] Update user instructions and recovery examples alongside the behavior.
  Keep generated books, profiles, private paths, recordings and logs out of Git.
- [ ] Revisit grouped listening review and passage-level repair if measured
  review or chapter replacement time justifies the work. Preserve approval
  before replacing audio. Defer automatic pronunciation edits and cast mode.
