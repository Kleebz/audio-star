# Audio-Star implementation history

Archived December 20, 2026. This is the previous plan, including the original
measurements and open questions. Follow the [current plan](IMPLEMENTATION_PLAN.md)
for priorities. Historical cleanup steps are not standing instructions.

**Decision, December 13, 2026** — Use Faster-Qwen 1.7B with full text per
segment, natural pace and 64 kbps AAC for new books. Keep automatic
pronunciation hints off after the [pronunciation trial](#10-pronunciation-trial). See
[BENCHMARKS.md](BENCHMARKS.md) for timings and listening feedback.
For earlier standard Qwen renders, use `--no-fast`.

The first mixed CPU/GPU book finished. The GPU verifier restored 525 earlier
transcripts and processed 2,847 remaining segments. The review flags did not
establish a systematic narration problem. Keep the audit for the next few
books and track confirmed defects separately from transcription differences.
The completed book was organized locally with its original audio and EPUB.
Its earlier export was archived separately. Render caches remain intact.

## Starting point

- Keep the approved American literary narrator, natural speed, Qwen3-TTS
  1.7B Base, and separate FP32 GPU generation and decoding passes.
- Keep one chaptered M4B with cover and library metadata, the audit report,
  synchronized JSON and WebVTT. Preserve optional split and readalong exports.
- The launcher selects 64 kbps AAC and `--compact-cache` for new staged jobs.
  `--no-keep-cache` can remove the entire matching working cache after a
  successful render, including speech tokens saved by earlier runs.
- The first long book has 31 extracted chapters. It started with CPU decoding.
  Imported WAVs can lack speech tokens. The legacy cache is separate and may
  share hard links with the staged cache. Preserve both during evaluation.

For a status check, use the original input path and synthesis options from
the repo root. Only this migration needs the additional reuse flag.

```sh
./render_book.sh "$BOOK" --reuse-cpu-cache --cache-status
```

Set `BOOK` to the original EPUB path first. Check whether a render is already
running before resuming. If interrupted, the same command without
`--cache-status` resumes it. Do not launch a second copy or delete existing
book caches as part of implementing this plan.

## 1. Compare performance and listening quality first

- [x] Compare both FP32 Qwen sizes with and without CUDA graphs, a Vulkan
  Qwen runtime, VoxCPM2 and Fish using matched prose and dialogue. Retain
  measurements in Git and listening samples locally. Include setup and
  decoding times, VRAM and transcription results.
- [x] Integrate the faster path behind `--fast` and isolate its dependencies,
  output names and checkpoints. Check deterministic repeatability and
  recovery after cache compaction.
- [x] Select Faster-Qwen 1.7B after the blind comparison.
- [ ] On the next requested full book, check memory stability, voice
  consistency, sustained temperatures and total time.

## 2. Make progress clear on resume

In `qwen_staged.py` and `audiobook.py`, use the same checkpoint accounting
for live progress and `--cache-status`.

- [x] Count segments across the whole book. For generation, count finished
  audio plus valid token-only segments. For decoding, count finished audio.
  Count each segment once, including imported WAVs.
- [x] Show restored, newly completed and remaining counts for each pass.
  For example, with 890 segments already audio, 34 saved token checkpoints
  and 4 new ones, generation is 928/3,372 and decoding is 890/3,372.
- [x] Estimate time remaining per stage after enough new samples. Exclude
  restored work from measured throughput. Keep routine model messages from
  obscuring the counter while preserving meaningful warnings and errors.

## 3. Recover from CUDA out-of-memory errors

The first long render ran out of GPU memory twice during token generation.
Chapter 26, segment 44 succeeded on resume. The second stop left chapter 28,
segment 101 next in line, with 152 segments still needing generation.
The cause is unknown. Both segments eventually completed.

- [x] In `qwen_staged.py`, handle CUDA out-of-memory errors during both
  token generation and waveform decoding. Release failed attempt references
  and unused GPU memory, then retry the same segment once. Reload only the
  active model if necessary. Let other errors and user interrupts propagate.
- [x] Keep the narrator, FP32 precision, chunk boundaries, decoder and cache
  key unchanged. Reuse saved tokens on decode retries. Advance progress only
  after the checkpoint is saved successfully.
- [x] If the retry fails, stop cleanly with all checkpoints intact. Report
  stage, chapter, segment, retry count and available VRAM when known. In
  `audiobook.py`, show the original resume command including migration flags
  instead of suggesting settings that select a different cache.
- [x] In `tests/test_qwen_staged.py`, simulate transient and persistent
  failures in each pass. Verify a single retry, unchanged prior checkpoints,
  no skipped or double-counted segments and successful resume after failure.
  Verify unrelated errors and Ctrl+C never trigger a retry.

## 4. Choose the bitrate

- [x] Encode a single lossless Frankenstein passage at 48, 64 and 128 kbps
  AAC-LC, with identical sample rate and gain. Keep the labels hidden.
- [x] Verify bitrate overrides reuse the synthesis cache.
- [x] Set the preferred 64 kbps target in the launcher and documentation.
  Leave the library copy alone unless a separate export is requested.

## 5. Speed up the speech audit

Keep full-book coverage by default. The audit flags likely skipped, repeated
or changed words for listening review. It cannot reliably judge pronunciation
or acting. At 506 of 3,372 segments, Whisper large-v3 averaged 17.7 seconds
per segment, projecting roughly 16.6 hours for the entire audit. The current
CPU verifier processes one segment at a time using eight threads.

- [x] Test CUDA transcription, batch sizes, resource use and controlled
  omissions and repetitions. See the results below.
- [x] Use standard single-segment GPU verification after Qwen releases the
  decoder, with automatic CPU fallback and explicit device overrides.
  Preserve old transcripts and record the backend for each segment.
- [x] Report restored, newly transcribed, remaining and checked counts.
  Exclude cached passages and the first model load from the ETA.
- [x] Test an independent acoustic replay check, interrupted recovery,
  cross-device checkpoint reuse and a two-chapter export.
- [ ] Defer further CPU concurrency testing until the cooling issue is
  resolved. Preserve report order and per-segment checkpoints.
- [ ] Evaluate overlapping CPU verification with GPU waveform decoding as
  completed WAVs become available. New token-only segments cannot be checked
  until decoded. Measure total time saved and any slowdown from contention.
- [ ] Check sustained temperatures, throughput and flagged passages during
  the next authorized full audit. Keep experimental batch transcripts
  separate if revisiting batching.

### Local Whisper audit measurements, 2026-12-12

Ryzen 9 3900X, GTX 1080 Ti, faster-whisper 1.2.1, CTranslate2 4.9.2,
large-v3, beam size 3, independent passages. Eight consecutive saved clips
totaled 172.67 seconds and 585 normalized source words. CPU time came from
original checkpoint intervals. GPU times cover reading and transcribing
the same WAVs after warm-up. Loading took about five additional seconds.
VRAM is total sampled device use including the desktop.

| Mode | Seconds | Peak VRAM | Peak GPU temp |
| --- | ---: | ---: | ---: |
| Original CPU, 1 worker × 8 threads | 146.1 | — | — |
| GPU, standard transcription | 15.8 | 3,171 MiB | 66°C |
| GPU, batch pipeline, 1 clip | 11.3 | 3,107 MiB | 71°C |
| GPU, batch pipeline, 4 clips | 7.8 | 5,027 MiB | 67°C |
| GPU, batch pipeline, 8 clips | 6.9 | 7,107 MiB | 69°C |

Standard CUDA `int8_float32` matched all eight normalized CPU transcripts.
The batch pipeline used explicit English, clip boundaries, no VAD and no
timestamp generation. It matched seven transcripts and all eight ratings.
The speedup includes those option changes. In 48 additional clips the
batch-of-eight path took 46.5 seconds versus 847.1 on CPU. Peak GPU temperature
was 76°C and VRAM reached 7,171 MiB. Four ratings switched between pass and
minor. Three clips over 30 seconds used standard transcription to avoid
truncation. These samples do not establish sustained thermal behavior.

For controlled checks, join three short clips with 250 ms gaps. Omit or
duplicate the middle clip and compare with the intact text. Four groups
produced 12 cases. All modes flagged all four omissions.

| Mode | Repetitions flagged | Clean clips flagged for review |
| --- | ---: | ---: |
| Standard GPU | 3/4 | 0/4 |
| Batched GPU without timestamps | 2/4 | 0/4 |
| Batched GPU with timestamps | 3/4 | 1/4 |

Two four-thread CPU workers triggered the temperature guard at 98.6°C
Tctl. A paced retry and a lighter two-worker attempt also stopped early.
There is no valid parallel CPU timing. The three-worker test was skipped.
All tests used isolated scratch files.

### Follow-up accuracy tests and integration

Tested the same 12 controlled clips and 16 real passages (1,132 normalized
words) against standard GPU Whisper. Batch runs used English, explicit clip
boundaries, no VAD and batches of up to eight. All modes caught four of four
omissions. Transcript agreement measures similarity to standard Whisper,
not ground-truth accuracy.

| Whisper settings | Repeats detected | Clean controls flagged | Matching real transcripts | Time for 16 real clips |
| --- | ---: | ---: | ---: | ---: |
| Standard, beam 3 | 3/4 | 0/4 | 16/16 | 31.9 s |
| Batch, beam 1, no timestamps | 2/4 | 0/4 | 13/16 | 10.3 s |
| Batch, beam 5, no timestamps | 2/4 | 0/4 | 13/16 | 14.6 s |
| Batch, beam 5, timestamps | 3/4 | 1/4 | 14/16 | 17.5 s |

**Decision** — Keep standard GPU Whisper and add a separate check for
replayed audio. Batching was faster but missed additional repeats or added
a false alarm. The combined check flagged all eight deliberate errors,
passed all four clean cases and processed a 30.11-second clip in full.
The copied audio controls cannot establish detection of differently voiced
repetitions. No automatic repair is performed.

Restoring a copy of all 525 prior CPU checkpoints required no transcription
and yielded 361 pass, 164 minor, zero review. The isolated two-chapter M4B
test passed on CUDA and reused both transcripts on a second CPU-mode export.
The actual book and its checkpoints were unchanged.

## 6. Verify exports before reclaiming space

- [x] In `audiobook.py`, validate temporary outputs before replacing a good
  export. Use FFprobe for stream properties, duration against source WAVs
  with a codec tolerance, ordered chapter markers, expected tags and cover.
  Check audio decodes through the end with FFmpeg.
- [x] Check all requested outputs, including split tracks, sync JSON, VTT
  and optional readalong EPUB. Verify timing bounds and audio references.
  Preserve the previous usable export and checkpoints on failure.
- [x] Keep speech audit results separate from file integrity. Report passages
  needing review and preserve their repair material. A transcription mismatch
  alone is insufficient reason to regenerate speech.

## 7. Add a compact cache policy

**Launcher default for new staged Qwen jobs** — After verified success, keep valid
speech tokens, settings and the segment mapping needed for recovery. Remove
redundant lossless intermediates. Recovery reproduced byte-identical audio and timing in the two-chapter test.

- [x] Keep `--keep-cache` for full retention and `--no-keep-cache` for explicit
  removal after success. Leave interrupted and failed jobs resumable.
  Keep `--cached-only` model-free and non-destructive. Explain how to rebuild
  WAVs from tokens with the original render command when required.
- [x] Validate every token checkpoint before removing its WAV. Preserve
  lossless audio wherever tokens are missing or invalid, especially migrated
  chapters. Preserve segment timing for synchronized text. Do not apply a
  token-based deletion rule to other engines.
- [x] Restrict cleanup to the matching render cache. Protect source books,
  final exports, other caches, narrator and model files. Report actual space
  reclaimed, accounting for hard links.
- [ ] Only if requested for the first book, re-export from completed WAVs with `--cached-only`
  to a separate output directory if the bitrate changes. Validate and listen
  before replacing the library copy. Review any one-time cleanup of existing
  staged and legacy caches with the user.

## 8. Verify and document

- [x] Extend `tests/test_qwen_staged.py` and `tests/test_full_book.py`.
  Cover interruption in both passes, mixed caches, invalid tokens, failed
  exports, retention choices and a second cleanup with nothing left to remove.
- [x] Run `.venv/bin/python -m pytest -q`. Use an isolated output and cache
  for a small two-chapter test with `samples/book_pipeline_smoke.txt`.
  Verify compact recovery skips speech generation, restores audio and timing,
  and supports a fresh export. Confirm full retention allows model-free export.
- [x] Update `README.md` and `AGENTS.md` with the selected defaults, recovery
  commands and measured results. Review the Git diff before committing.
  Keep real books, generated audio, caches and logs out of Git.

## 9. Library organization and preflight

- [x] Publish complete Audiobookshelf folders with original EPUB, available
  cover, OPF, audio and synced text. Keep partial exports and reports separate.
- [x] Import the completed book with verified hashes and updated sync links.
- [x] Check likely language, unusual chapters, expected time, size, free
  space, VRAM and duplicate jobs before rendering. Expose `--preflight`.
- [x] Test publication, import, cache reuse, collision protection and locks.
- [x] The first organized book imported successfully into Audiobookshelf.

## 10. Pronunciation trial

Prioritize understanding a sentence on first listen without requiring the
listener to find and respell words book by book. Keep the trial separate
from production renders, checkpoints and the launcher defaults.

1. **Try full-text conditioning first.** Compare Faster-Qwen 1.7B Base
   with the full passage supplied up front against VoxCPM2 using
   [the same short story](samples/pronunciation.txt). Listen once without
   text, then check the names, places and both readings of *read* and
   *wind*. Record where the listener lost the meaning or immersion.
   This pair compares engines. It cannot isolate the effect of changing
   Qwen's text mode. Check incremental versus full on the same difficult
   sentence before adopting a different default.
2. **Consider automatic pronunciation hints next.** If recurring problems
   remain, identify repeated names, places and context-dependent words
   before synthesis. Trial high-confidence spoken forms on complete
   sentences. Skip uncertain substitutions, check for unnatural pauses,
   preserve the original text in sync files and include changes in cache
   identity. Avoid requiring a hand-written dictionary for each book.
3. **Defer phoneme verification and selective regeneration.** Only revisit
   if simpler measures fall short. Measure false alarms on listener-rated
   audio before considering any automatic replacement. Whisper returned
   all 75 occurrences of Munich in the first book despite concerns about
   its pronunciation.

### First listening pair

Open `out/pronunciation/index.html` locally. The two WAVs use the American
literary reference and transcript, seed 342, natural pacing, identical
text without respellings and matching loudness (−24.6 LUFS).

- Faster-Qwen 1.7B FP32, 19.05 seconds. The isolated trial set
  `non_streaming_mode=True` during prompt preparation. Full mode used
  394 initial positions and incremental mode used 264. Both had only
  padding left to feed during generation. This short passage already
  fit the incremental prompt, so full mode changed text placement
  without providing additional words. At the time of this trial the
  launcher required incremental mode for `--fast`.
- VoxCPM2 FP16, 22.78 seconds. Use the continuation prompt, 10 steps,
  guidance 1.6 and the standard cache. Lowered the pitch by 1.15
  semitones after generation, preserving timing. Median pitch was
  94.3 Hz compared with Qwen's 95.0 Hz.

**Listener feedback** — The listener leans toward Faster-Qwen overall.
Munich and other difficult words sounded better in this Faster-Qwen
reading than in earlier narration. Vox still sounded better on *Genevese*.
The WAVs and player are local test outputs.

### Faster-Qwen pronunciation and memory trial

Open `out/qwen-pronunciation/index.html` locally. The experiment varies two
settings independently on the same train passage. Compare the default
with 1 to hear the text mode change, then 1 with 1 + 2 to hear what the
hints add in full mode. Use 2 versus the default to check hints alone.
All four runs used separate processes, seed 342, the same narrator and
transcript, FP32, GPU graphs and staged decode. Only the gain was adjusted
after normal narration cleanup. The launcher and book caches are unchanged.

The hint prototype detects capitalized words within sentences, looks up
US and UK Misaki entries and uses a limited phonetic spelling conversion
where the pronunciations agree after vowel normalization. It produced
`Myoonik`, `Prahg` and `Edunburra`. The local dictionaries lacked
*Genevese*, so the experiment also used one manually supplied pronunciation
from [Dictionary.com](https://www.dictionary.com/browse/genevese), converted
to `Jenuveez`. Neither hint run rewrote Jacques, Siobhán, read or wind.
These spellings are experimental. Keep them out of the default workflow.

| Faster-Qwen setting | Audio seconds | Context used of 1,024 | Peak GPU allocation in PyTorch (MiB) | Peak total GPU use (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Original incremental | 20.87 | 537 | 7,768 | 8,683 |
| 1 · Full text | 19.05 | 644 | 7,840 | 8,785 |
| 2 · Hints | 18.97 | 511 | 7,768 | 8,683 |
| 1 + 2 · Both | 20.97 | 676 | 7,854 | 8,785 |

All four clips measured −24.6 LUFS. The unadjusted WAV for 1 was
byte-identical to the earlier Qwen take. Total GPU use includes other
applications and was sampled every 200 ms on the GTX 1080 Ti. Each
setting was tested once.

**Listener feedback** — The hint made Munich sound much worse. Reject
`Myoonik` and keep the original spelling. Whisper also transcribed Munich
as *Majunik* in both hinted takes and as *Munich* in the other two.
Dictionary agreement alone does not establish that Qwen will read a
respelling correctly. Leave automatic hints off.

The listener heard no pronunciation difference between the default and
full text (1). Full text flowed slightly more naturally, with comfortable
spacing between sentences. Internal quiet stretches of at least 200 ms
below −46 dBFS (10 ms RMS frames) totaled 6.38 s in the default take and
4.89 s in full mode. This accounts for 1.49 s of the 1.82 s difference
in duration. The listener preferred full text for pacing. This passage
showed no pronunciation benefit.

**Long segment check.** The previous book's 547-character table of
contents segment (section 2, segment 38) exhausted the full-text context.
The prompt occupied 491 positions, leaving 533 for generation. The GPU
still had 2,321 MiB free at the lowest reading. The renderer correctly
rejected the incomplete output. No checkpoint or book was replaced.
Retrying just that segment with the existing paragraph-aware splitter
and a 320-character limit preserved the source text. Both pieces
rendered successfully, using 839 and 640 positions respectively.

### Shipped locally

- [x] Default new Faster-Qwen jobs to full text. Exact earlier incremental
  jobs resume automatically if no full cache matches. Explicit modes take
  precedence. Standard Qwen keeps its previous launcher settings.
- [x] Split only a passage that hits the context limit, starting at 320
  characters for long text. Keep checkpoints for each piece in a nested
  `.parts` directory and preserve neighboring checkpoint paths.
- [x] Reproduce the failure on the GTX 1080 Ti using the original 547
  characters in an isolated cache. The launcher retried the two pieces,
  verified the M4B and compacted the cache. Rebuilding from tokens reused
  both transcripts and reproduced identical M4B, JSON and WebVTT bytes.
  The audit reported two minor differences and zero review flags.

## 11. Listening quality

- [x] Include advisory, chapter-relative `listening_warnings` for long
  internal quiet periods and unusually high or low segment levels.
  Preserve playback dynamics, transcript scores and cache policy.
- [ ] Review warnings from the next books before adjusting thresholds.

## 12. Illustrated EPUB import

- [x] Recover initial letters in marked image drop caps, rejoin Gutenberg
  chapters split across consecutive files and skip standalone image links
  labeled “back”. Use a new extraction version only for affected EPUBs.
- [x] Inspect all 61 chapter openings in the downloaded *Pride and Prejudice*
  edition. See section 14 for updated numbering after contents cleanup.

## 13. Chapter repair

- [x] Audition a new chapter with `--regen-chapter N`. Keep the published
  copy intact and support optional chapter-specific pronunciation rules.
- [x] Publish on `--accept-chapter N`, reuse the other chapters, refresh
  audit and timing files and preserve the choice across cache compaction.
- [x] Verify the two-chapter Faster-Qwen sample. A chapter 1 replacement
  moved chapter 2 by 170 ms. Both transcripts were reused on acceptance.
  Rebuilding from tokens reproduced the updated book byte for byte.

## 14. Source completeness before synthesis

- [x] Preserve short TXT introductions, heading-only sections, ambiguous
  EPUB titles, captions and supplementary text. Check extracted chapters
  against the reading-order text before selecting a preview or chapter.
- [x] Report exclusions through `--import-report` and save the report beside
  other local reports for library renders. Flag detached text for review.
- [x] Compare against four local EPUB baselines. *A Tale of Two Cities* and
  *Grimms' Fairy Tales* lost only linked contents lists. The finished
  31-chapter book kept identical text and all 3,372 cached audio segments.
  *Pride and Prejudice* retained the preface, 61 story chapters and 67
  captions. Chapter I is now CLI chapter 2 in this edition.

## 15. Portable profiles and contributor validation

- [x] Inspect hardware and runtime packages offline with `--doctor --json`.
  Keep the default launcher compatible with existing GTX 1080 Ti checkpoints.
- [x] Select a TOML profile and isolated interpreter. Provide a waveform
  adapter example with cache separation by model revision and code digest.
- [x] Validate interruption, restart and synchronized M4B export on the
  supplied sample using Faster-Qwen, standard Qwen, Kokoro CPU and the
  model-free tone adapter. Both Qwen audits passed on this machine.
- [ ] Review [community evidence](docs/VALIDATION.md) before promoting
  profiles for additional hardware.

## Later candidates

1. **Passage repair.** Revisit smaller replacements if whole chapters
   prove too costly and we can preserve natural transitions.
2. **Notifications.** Optionally report completion or failure on the desktop.

Defer multi-voice narration, player and AI assistant work, media-server
automation and broader model comparisons until several full books have been
reviewed.

### Future optional multi-character narration

The single-narrator workflow remains the baseline. A future cast mode could
first identify dialogue and its speaker from the surrounding book context,
preserving the original words; then associate stable, synthetic reference
voices with character IDs. It should support subtle delivery changes with the
main narrator as well as separate character voices, use the narrator whenever
speaker attribution is uncertain, and retain the same chapter caching and audit
stages. This is deliberately separate from the initial full-book workflow;
unreliable speaker attribution or frequent voice switching can hurt listening
quality more than it helps.
