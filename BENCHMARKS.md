# Local narration comparison · December 12, 2026

**December 21 update** · The workstation now uses [audio.cpp](#audiocpp-profile-validation--december-21-2026)
for new books. Faster-Qwen remains available for earlier jobs and rollback.

**December 13 selection** · Faster-Qwen 1.7B, 64 kbps AAC. On a GTX 1080 Ti, changing
the runtime cut the time for two passages from 63.65 to 28.71 seconds at
1.7B and FP32. Changing only the model size saved VRAM but essentially no
synthesis time. The smaller model with CUDA graphs was the fastest. The listener
preferred standard 1.7B for prose, found its dialogue timing similar to
Faster-Qwen 1.7B and accepted the faster runtime. The 0.6B dialogue opening
sounded rushed. Use `--no-fast` for standard Qwen.

## Matched readings

One completed trial per configuration, using the two checked-in passages
`samples/narration_prose.txt` and `samples/expressive.txt`. Both used the
same American literary reference WAV and transcript, seed 342 per passage,
native pace, no pronunciation edits and the usual silence trimming. Sampling
implementations differ, so the seed does not guarantee identical performance
or delivery. The faster renderer uses captured CUDA graphs for the talker
and code predictor, reducing repeated CPU work per speech token.

| Model and runtime | Audio (s) | Synthesis (s) | Speed | Min per audio hour | With setup (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 1.7B FP32 | 36.96 | 63.65 | 0.58× | 103 | 76.77 | 8,507 |
| Faster-Qwen 1.7B FP32 | 36.46 | 28.71 | 1.27× | 47 | 43.24 | 8,722 |
| Qwen 0.6B FP32 | 36.73 | 63.80 | 0.58× | 104 | 73.40 | 5,027 |
| Faster-Qwen 0.6B FP32 | 37.25 | 23.35 | 1.60× | 38 | 34.83 | 5,173 |
| Qwen 1.7B Q8_0 v2, audio.cpp | 39.27 | 37.08 | 1.06× | 57 | 37.11 | 6,178 |
| VoxCPM2 FP16 continuation | 41.63 | 48.72 | 0.85× | 70 | 71.19 | 8,381 |
| Fish S2 Pro Q8_0, audio.cpp | 37.80 | 56.64 | 0.67× | 90 | 56.69 | 9,875 |

Speed is finished audio divided by synthesis time. Minutes per hour are
extrapolations of these short trials, excluding verification and packaging.
With setup includes imports inside the worker, model loading and writing WAVs.
Staged Qwen used incremental conditioning, GPU generation and separate GPU
decoding. Standard and fast 1.7B spent 62.14 and 27.17 seconds on tokens,
then 1.51 and 1.55 seconds on decoding. First-use graph capture is included.
The alternative Vulkan CLI (audio.cpp 0.9.8) reloads for each passage, so its
synthesis column includes startup. It internally reported 31.20 seconds for
Qwen and 46.29 for Fish. Fish used a 32-frame codec window.

Local CUDA Whisper large-v3 passed all seven dialogue takes. All seven prose
takes had minor differences around *Genevese* or *counsellors*. No take hit
the review threshold. That cannot establish pronunciation or acting quality.
Listen for delivery, omitted words, unusual pauses and voice drift.

The host used a Ryzen 9 3900X and GTX 1080 Ti. Workers were restricted to
one CPU core. VRAM includes desktop usage, sampled roughly every half second.
A temperature guard stopped two preliminary runs during the smaller-model
experiments. The completed runs peaked at 68–79°C GPU
and 79–88°C CPU. No power or fan settings were changed. These are short
measurements and do not establish full-book thermal or memory stability.

## Integrated checks

Repeating the 1.7B graph test through `compare_models.py` in the isolated
runtime took 28.86 seconds for synthesis and reproduced both original
graph-rendered WAVs byte for byte. A separate 0.6B graph render of
`samples/model_eval_longer.txt` produced 45.53 seconds in 47.8 seconds,
including CUDA audit and export. Both segments passed.

A fresh two-chapter Faster-Qwen 1.7B test produced 18.18 seconds including
pauses. The CLI took 42.7 seconds including startup, both synthesis stages,
CUDA audit and verified M4B export. After automatic compaction, rerunning
with `--keep-cache` restored both token checkpoints and transcripts, decoded
two WAV segments, and reproduced byte-identical M4B, JSON and WebVTT in
5.8 seconds. A cached-only 64 kbps re-export including a readalong EPUB
finished in 1.3 seconds. Only isolated test caches were used.

The separate blind bitrate test uses the same 26.09 s lossless Frankenstein
segment for each mono 24 kHz AAC-LC encode. Measured audio rates were
47.5, 63.0 and 121.1 kbps for 48, 64 and 128 kbps targets. The listener preferred
64 kbps and heard little difference between 48 and 128. The launcher now
targets 64 kbps. Use `--bitrate 128` to restore the previous target.

## Repeat a short comparison

Use an isolated output directory per run. The comparison CLI saves a WAV and
timings JSON per take. The staging test holds tokens in memory for these short
inputs. Use the book launcher for resumable work.

```bash
passages=(samples/narration_prose.txt samples/expressive.txt)
common=(--reference voices/american-literary.wav --seed 342 --offline)
qwen=(--engine qwen --device cuda --dtype float32 --qwen-decoder staged)
.venv-qwen/bin/python compare_models.py "${passages[@]}" "${common[@]}" "${qwen[@]}"
.venv-qwen-fast/bin/python compare_models.py "${passages[@]}" "${common[@]}" "${qwen[@]}" --fast
# Add --qwen-size 0.6b to either command to test the smaller Base checkpoint.
.venv-vox/bin/python compare_models.py "${passages[@]}" "${common[@]}" --engine vox --device cuda --dtype float16
# Supply local paths to audio.cpp and the corresponding GGUF checkpoint.
.venv/bin/python compare_models.py "${passages[@]}" "${common[@]}" --engine gguf --audiocpp "$CLI" --model "$QWEN_GGUF" --threads 1
.venv/bin/python compare_models.py "${passages[@]}" "${common[@]}" --engine fish --audiocpp "$CLI" --model "$FISH_GGUF" --threads 1
```

For comparable CPU scheduling, prefix each invocation with `taskset -c 7`
and set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`.
The original timing harness also saved the staged token checkpoints to disk.

## Release validation on the GTX 1080 Ti

- Staged FP32 GPU generation and decoding verified with the bundled two-chapter
  smoke input, both segments passing the local speech audit. On the same saved
  tokens, standalone FP32 GPU decoding took 1.4 seconds versus 30.3 seconds on
  CPU for 16.8 seconds of speech, with identical sample counts and waveform
  correlation above 0.99999998 relative to the saved PCM. This measures only
  decoding, not the total speedup of a full audiobook.
- Real Qwen FP32 synthesis of a 372-word, two-chapter local validation anthology
  containing the complete narrative prose of Beatrix Potter's *The Story of
  Miss Moppet* and *The Story of a Fierce Bad Rabbit* (Project Gutenberg
  [14848](https://www.gutenberg.org/ebooks/14848) and
  [45265](https://www.gutenberg.org/ebooks/45265)).
- Deliberate interruption after chapter 1, then successful restart; the
  completed chapter's content hash and modification time remained unchanged.
- Five synthesized segments audited: four exact normalized text matches,
  one minor recognition disagreement, no substantial discrepancies.
- M4B title/author, cover, audiobook media-type flag, two chapter markers and
  synchronized text verified; MP3 split export and narrated EPUB packaging
  reused the same recordings. EPUBCheck 5.3.0 reported zero errors/warnings.
- The entire supplied 74,952-word *Frankenstein* source was exercised with a
  model-free test waveform: all 29 sections and 1,034 segments were retained
  in the M4B and text index, and re-exported without synthesis. This tests
  novel-scale pipeline structure, not full-length neural narration quality.

## Controlled model comparisons

Choose one synthetic or consented reference WAV with its matching TXT transcript
and reuse it for every candidate. The same source passage should be rendered
without pronunciation substitution, speed changes, or other mastering.

```sh
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine qwen --reference path/to/reference.wav --device cuda --dtype float32 --qwen-decoder cpu
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine vox --reference path/to/reference.wav --device cuda --dtype float16
```

The first passage is prose with uncommon vocabulary; the second tests dialogue,
emotion, and narrative transitions. Add `samples/model_eval_longer.txt` for
a longer comparison. Results remain at each model's native
sample rate, with only boundary cleanup, and include JSON run metadata.
Listening tests are essential: word-error estimates and average speech rate
do not measure expressiveness.

### Local listening-test results

On a GTX 1080 Ti, Qwen3-TTS 1.7B Base in FP32 (GPU talker, CPU decoder) was
preferred overall for expressive narration, particularly changes of emotion
within dialogue. VoxCPM2 in FP16 and Fish S2 Pro in Q8 Vulkan also produced
strong results and remain viable alternatives, not just speed-oriented
fallbacks. Qwen's pronunciation of the rare word *Genevese* was less convincing;
the hyphenated override corrected the sounds but made the delivery awkward.
This isolated issue is not sufficient to disqualify an otherwise strong model.

A subsequent complete 300-word letter from *Frankenstein* used the same
selected American narrator for both Qwen FP32 and VoxCPM2 continuation mode.
Both passed the local audit without substantial text discrepancies. Qwen's
natural pacing (about 171 WPM) and phrasing were preferred over Vox's
(about 152 WPM), particularly the timing of pauses. Qwen is therefore the
primary quality-first engine for this workflow; Vox and Fish remain available.

For future model releases, use these small retained benchmark inputs and the
bundled reference instead of keeping generated audition recordings. Evaluate
full chapters as well as short samples. Automated text checks are not a
substitute for listening to pronunciation and delivery.

For future model selection, consult external comparisons before running new
local auditions:

- [Hume's Voice Replication Leaderboard](https://www.hume.ai/blog/introducing-the-hume-voice-replication-leaderboard):
  blind human ratings of naturalness, audio quality and speaker identity,
  including Qwen3-TTS, VoxCPM2, Fish S2 Pro and Higgs TTS 3.
- [Community tts-bench scores](https://5uck1ess.github.io/tts-bench/scores.html):
  common prompts, automated quality and intelligibility scores, and listening
  samples. Its small prompt set does not establish long-form reliability.
- [Hugging Face Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard):
  standardized intelligibility and voice-cloning comparisons with audio samples.
- [HAW Hamburg long-form synthesis thesis](https://reposit.haw-hamburg.de/bitstream/20.500.12738/20211/1/BA_Automatisierung_der_KI-basierten_Generierung_laengerer_Audioinhalte.pdf):
  a small German-language comparison found fewer inter-segment loudness and
  voice-character changes with VoxCPM2 than Qwen3-TTS. Both exhibited issues
  on unsegmented long text.

External results are useful for shortlisting, but different reference voices,
precisions, runtimes and text lengths can change the ordering.

Two larger experimental candidates can also be auditioned using the
[audio.cpp](https://github.com/0xShug0/audio.cpp) local runtime and its
[GGUF packages](https://huggingface.co/audio-cpp/audio.cpp-gguf).
The portable Linux Vulkan build has been tested on a GTX 1080 Ti; the
nonportable build requires CPU instructions unavailable on some systems.
Fish Audio S2 Pro is also integrated into the audiobook renderer; Higgs TTS 3
remains a comparison backend due to observed long-form repetition.

```sh
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine fish --reference path/to/reference.wav --audiocpp path/to/audiocpp_cli --model path/to/fish-audio-s2-pro-q8_0.gguf --backend vulkan
python compare_models.py samples/narration_prose.txt samples/model_eval_dialogue.txt --engine higgs --reference path/to/reference.wav --audiocpp path/to/audiocpp_cli --model path/to/higgs-audio-v3-tts-4b-q8_0.gguf --backend cpu
```

These candidates' weights have upstream usage restrictions distinct from
Audio-Star's MIT code license; review the
[Fish Audio license](https://huggingface.co/fishaudio/s2-pro) and
[Higgs TTS 3 license](https://huggingface.co/bosonai/higgs-tts-3-4b)
before commercial use or redistribution.

## December 20 follow-up

**Initial review.** The [subsequent trials](#open-panel-follow-up--december-20-2026)
used the same full-text setting for both runtimes.
The matched December 12 monitor files contain elapsed time, CPU Tctl, GPU
temperature, memory use, utilization and GPU board power. Integrating power
between consecutive samples gives the following estimates. Each monitor
window includes startup and a little time outside the timed synthesis worker.

| Streaming FP32 pilot | Wall seconds | CPU Tctl peak °C | GPU start → peak °C | Mean GPU W | GPU Wh | GPU Wh per audio hour |
|---|---:|---:|---:|---:|---:|---:|
| Standard Qwen | 76.77 | 88.1 | 50 → 69 | 104 | 2.25 | 219 |
| Faster-Qwen | 43.24 | 84.3 | 69 → 73 | 126 | 1.56 | 154 |

Both hit 100% GPU utilization. Faster-Qwen averaged about 21% more GPU
power but used about 30% less GPU energy per audio hour in this one pilot.
The differing starting temperatures, unknown panel position and room
temperature, short durations and earlier streaming mode rule out a sustained
heat conclusion. These figures do not measure whole-PC consumption. The
next comparison should use the same full-text setting in both workers.

- **English audit — defer adoption.** An initial attempt was held at the
  cooldown check. A guarded one-thread CPU large-v3 pilot on the saved
  public clips stopped at 23.66 seconds when Tctl reached 85°C. The GPU
  read 57°C. The owner confirmed the side glass was already off and the
  original CPU cooler was installed during this December 20 test. The
  cutoff was reached on the last sample. There is no sustained reading
  at 85°C or matched English timing. This occurred without Qwen synthesis.
  It does not establish whether a replacement cooler is needed.
  Keep automatic language detection. Tests cover independent keys and
  preservation of automatic transcripts.

  Rechecking both archived takes without model inference recovered exact
  automatic-mode transcripts for prose and dialogue. Both prose clips had
  minor recognition disagreements, including *Genevese*. Both dialogue
  clips passed. Reusing each dialogue alone against the combined expected
  text triggered review for both deliberate omissions. The independent
  replay check flagged both inserted repeats (offsets 13.51 s and 13.01 s)
  and neither clean joined clip (37.21 s and 36.71 s). Those joins and
  repeats have no cached transcript. These checks verify the controls
  only. Explicit-English accuracy and speed remain unmeasured.
- **Pairs — defer live trials.** The two historical memory failures were
  during single-passage token generation. Their cause is unknown. An earlier
  smaller-model attempt also ended at its CPU guard. No evidence identified
  paired input as the cause. Decode accounted for only 1.51 of 63.65
  synthesis seconds on standard Qwen. Even eliminating it entirely would
  save just 2.4% on this sample. Do not trade narration quality for that
  improvement. Pair capture, per-item reference trimming, order checks,
  memory gates and an M4B export passed with synthetic data only.
- **Upstream — keep 0.5.4.** The [release listing](https://github.com/andimarafioti/faster-qwen3-tts/releases)
  still identifies 0.5.4 as latest. The [open batching proposal](https://github.com/andimarafioti/faster-qwen3-tts/pull/150)
  reports BF16 on a 32 GiB RTX 5090. It does not establish compatibility
  with the staged FP32 GTX 1080 Ti setup. Revisit after an official release
  with usable local weights. No fork, downloads or dependency changes.
- **Recovery — pass.** Three isolated tone-adapter runs preserved chapter
  one and verified the finished two-chapter M4B and synchronized text.
  Median time including restart was 0.739 s (0.720–0.819 s) for 7.3 s of
  test tones. These timings measure pipeline overhead only. No new listener
  judgments were collected.

See the [sample and cooling procedure](docs/VALIDATION.md#isolated-timing-and-listening-trials).

## Open-panel follow-up · December 20, 2026

The owner authorized supervised comparisons with the side glass removed.
The original CPU cooler was still installed. Room temperature was unknown.
These runs used isolated offline samples, automatic temperature and memory
stops, and a single active model at a time. No production jobs were resumed.

### Whisper language selection

The two GPU runs used local large-v3 with beam 3, CUDA int8_float32,
one CPU thread, replay checks enabled, no CPU fallback, no transcript
reuse and a separate warm-up. Each of three measured passes contained
the same prose, dialogue, a 36.71-second join, an omission and a repeat.
The clean set includes the joined clip, so the three timings measure
different boundaries on two passages rather than three independent texts.

| Median transcription seconds (range) | Automatic | English |
|---|---:|---:|
| Three clean clips | 6.61 (6.58–6.69) | 5.42 (5.36–5.48) |
| All five including errors | 25.11 (24.67–25.34) | 23.30 (22.79–23.55) |
| CPU Tctl peak °C | 82.6 | 80.5 |
| GPU peak °C | 73 | 74 |
| Sampled device peak MiB | 5,259 | 5,132 |

Explicit English reduced clean-clip transcription time by 18% and the
five-clip time by 7%. The repeated passage triggered especially slow
decoding. These figures exclude startup, file reads and replay checks.
All 15 ratings agreed, including six reviews for the deliberately damaged
clips. The clean prose and joined clips still had minor recognition
disagreements. Fourteen of 15 transcripts were identical. In one English
trial the transcript lost the repeated passage. The independent acoustic
check preserved the review flag. Keep this check. English is suitable for
further trials on known English material. Preserve automatic detection
for unknown or multilingual input.

### Matched full-text Qwen runs

Both runtimes used the same Qwen3-TTS 1.7B Base revision, FP32 CUDA,
bundled narrator and transcript, natural pace, full-text conditioning and
seed 342 per passage. Each process ran the same prose and dialogue once
cold, then twice warm. Results include the two WAVs and a validated
64 kbps chaptered M4B. They exclude Whisper, book import and delivery.

| Metric | Standard Qwen 0.1.1 | Faster-Qwen 0.5.4 |
|---|---:|---:|
| Warm audio duration per take | 39.14 s | 39.14 s |
| Median warm token generation | 67.47 s | 28.64 s |
| Median warm waveform decode | 1.59 s | 1.60 s |
| Median warm assembly and export | 0.50 s | 0.50 s |
| Warm stages, median (range) | 69.56 s (69.46–69.66) | 30.74 s (30.69–30.79) |
| Warm minutes per audio hour | 106.6 | 47.1 |
| Three takes including setup and shutdown | 227.44 s | 107.71 s |
| CPU Tctl start / median / peak °C | 65.9 / 67.9 / 83.8 | 64.5 / 70.9 / 82.5 |
| GPU start / median / peak °C | 61 / 63 / 69 | 59 / 68 / 72 |
| GPU utilization median / peak | 39% / 100% | 99% / 100% |
| Sampled device peak memory | 8,612 MiB | 8,731 MiB |
| Minimum free VRAM | 2,546 MiB | 2,427 MiB |
| Peak SM / memory clocks | 1,898 / 5,508 MHz | 1,898 / 5,508 MHz |
| Peak GPU fan | 52% | 50% |
| Average GPU board power | 113.4 W | 149.9 W |
| GPU board energy over process window | 7.17 Wh | 4.49 Wh |
| Estimated GPU Wh per audio hour | 219.7 | 137.6 |

Faster-Qwen reduced warm elapsed time by 56% and sampled GPU energy per
audio hour by 37%. Its average board power was 32% higher. Temperatures
and energy use the entire process window. Neither GPU thermal slowdown
flag appeared in the samples. Both CPU peaks occurred near the end of
the process after device memory use had fallen below 1 GiB. This
comparison lasted minutes and cannot establish multi-day stability,
total PC energy use or a safe full-book processing rate.

**Quality check.** On both warm repeats, all speech codes matched between
runtimes for both passages, excluding the reference prefix. The WAVs
differed by at most one integer step in 16-bit PCM. The cold dialogue
also matched, but cold prose differed (13.45 s standard, 13.34 s fast).
No raw out-of-range samples were recorded on either runtime. This result
is specific to these clips and seed. The new blind review contains all
four warm recordings, individually checked against their source PCM.
Listening scores are pending. Keep Faster-Qwen 1.7B.

### Batching and CPU monitoring

The new Whisper comparison uses eight short clips including a deliberate
omission and replay, plus a 36.71-second clip for standard transcription.
The independent replay check runs on every mode. The first standard
worker stopped 3.36 s after launch. CPU Tctl was 62.5°C at launch, 81°C
at the first poll, then rose from 77.5°C to 87°C on the last two polls.
GPU temperature was 60°C and GPU utilization 1% on the last poll.
The 85°C experiment cutoff ended the process before any timing was saved.
This does not show a sustained 87°C or identify its cause. There was no
batched inference in that worker.

After review, the supervisor began tracking CPU excursions separately
from sustained heat. The local live limits are 89°C immediately, 85°C
for three seconds, or three excursions to at least 85°C in 60 seconds.
Preflight still stops at 85°C. The GPU limits and memory checks remain
in force. See the [monitoring procedure](docs/VALIDATION.md#before-any-live-run).
These settings apply only to supervised comparisons.

### Whisper GPU batching

Each mode used English large-v3 on CUDA, beam 3, timestamps, no VAD,
one CPU thread and no CPU fallback. After one warm-up, two timed passes
each processed 200.92 s of audio. Eight short clips included six readings
of two passages, an omission and a repeat. All modes transcribed the
36.71 s join separately using standard Whisper. The full check includes
the long clip, transcript scoring and independent acoustic replay check.
It excludes startup and initial loading of the WAVs.

| Metric | One clip at a time | Groups of four | Groups of eight |
|---|---:|---:|---:|
| Median short transcription, s | 22.07 | 7.91 | 7.07 |
| Full check, median s (range) | 24.80 (24.76–24.84) | 10.63 (10.62–10.65) | 9.80 (9.80–9.81) |
| Sampled device peak MiB | 5,538 | 4,949 | 7,363 |
| CPU Tctl peak °C | 69.1 | 85.5 | 80.3 |
| GPU peak °C | 72 | 70 | 70 |
| Mean GPU board power, W | 184 | 170 | 168 |
| GPU board energy per process, Wh | 2.93 | 1.36 | 1.26 |

Power and energy include setup, warm-up and both passes. No GPU thermal
slowdown appeared. During the four-clip run the monitor saw two consecutive
high CPU readings. It measured below 85°C again 0.96 s after the first
high sample. That interval is approximate. The other two modes recorded
no CPU excursions. These short tests cannot resolve the earlier 87°C
event, make a cooler recommendation or establish sustained temperatures.

All 36 batched ratings agreed with the first standard pass. Both deliberate
errors were flagged on every pass with no extra review flags. Only the
repeated clip had normalized transcript differences, including between
the two standard passes. Keep the replay check.

**Advance groups of four to wider validation only.** They reduced full
check time by 57% on this set. Eight saved another 0.83 s at a cost of
2,414 MiB more sampled peak memory. The repeated clip was unusually slow
in standard mode. Measure a diverse clean chapter with normal passage
lengths and review any changed ratings before estimating book savings.
Keep automatic language selection and single-clip audits in production.

### Standard Qwen pairs

The first two individual requests took 64.53 s to generate codes. The
first pair took 43.52 s with 2,410 MiB initially free and 1,905 MiB
required. The two passages used 176 and 332 speech steps individually,
then 176 and 338 as a pair. The first passage matched exactly. The second
differed. The seed resets for each individual request and once for the
whole pair. These data cannot establish a listening preference.

**Stopped before the second pair.** After the next two individual requests
(65.12 s), the GPU had 1,894 MiB free. The reserve was 2,251 MiB, including
the stage's previous peak allocation above current use and a 1,536 MiB
margin. The check prevented another attempt. No CUDA out-of-memory error
occurred. Peak device use was 9,273 MiB, CPU Tctl peaked at 75.1°C and
the GPU at 67°C with no recorded thermal slowdown. The test ended before
waveform decoding, export or audio review. Paired decode has synthetic
coverage only. No retries ran.

**Reject paired generation on this setup.** Even the one successful pair
took longer to generate codes than the first Faster-Qwen singles (29.69 s)
on the same text. There is no repeatable gain over the existing setup.
Defer paired decoding. Single decoding accounted for about 1.6 s of
the 30.74 s warm Faster-Qwen stages. Keep sequential Faster-Qwen 1.7B,
the approved voice and offline production settings. No upgrades, book
regeneration or queue changes were made for these comparisons.

## One-minute Whisper trials · December 21, 2026

**Prefer three clips for further testing.** Two and three completed the
target. Four saved another 2.64 s on the matched material but crossed the
CPU guard. No retry ran. Production settings are unchanged.

With the side glass off, run sizes 2, 3 and 4 sequentially after cooldown.
Reuse the previous nine sample WAVs and standard GPU ratings, verifying
each hash, runtime and model revision. Use the same English large-v3
CUDA settings, timestamps, beam 3 and replay checks. After a separate
warm-up, finish whole passes until at least 60 s of verification. Cycle
the eight short controls through sets of 12 for full batches of every
size. Alternate two long fallbacks with one. No transcript cache hits.

| Measurement | 2 | 3 | 4 |
|---|---:|---:|---:|
| Target reached | Yes | Yes | No |
| Completed timed work, s | 71.19 | 67.99 | 49.44 |
| Completed clips | 54 | 54 | 41 |
| Same first 41 clips, s | 54.48 | 52.08 | 49.44 |
| Short transcription only, first 36 short clips, s | 40.74 | 38.35 | 35.71 |
| Estimated mean GPU W, matched work | 202 | 209 | 208 |
| Estimated GPU Wh, matched work | 3.05 | 3.03 | 2.85 |
| CPU Tctl median during matched work, °C | 63.3 | 63.5 | 82.1 |
| CPU Tctl start / peak, °C | 53 / 72.8 | 61.3 / 74.8 | 59.5 / 87.5 |
| GPU start / peak, °C | 54 / 73 | 60 / 73 | 60 / 73 |
| Peak device memory, MiB | 3,949 | 4,717 | 5,101 |

The first three passes contained 915.99 s of audio including five long
fallbacks. Power estimates integrate sampled board power over those timed
passes using the audit and telemetry file times for alignment. Peaks cover
the entire process including startup. No GPU thermal slowdown was recorded.
The two complete runs each verified 1,205.52 s of audio. Across all 149
completed checks, every rating matched standard Whisper. All 16 omissions
and 16 replays were flagged. Only the replay control had normalized wording
differences. These repeated checks use a small set of recordings.

The four-clip process stopped at 63.18 s from launch, about 56 s into
verification. The unfinished fourth pass is excluded. Tctl reached at
least 85°C three times within 60 s, starting at 3.37, 46.31 and 63.18 s.
The first excursion preceded timed verification. The first post-stop
reading was below 85°C. The fixed run order, different starting temperatures
and single run per size limit conclusions about the cause. This comparison
cannot establish sustained chapter or book performance.

### Acoustic checks alone

On December 21 the default switched to acoustic checks for the launcher
and built-in Qwen profiles. Full Whisper transcription remains available
with `--audit`. A CPU-only check in the Faster-Qwen environment processed
the original nine clips (200.92 s of audio) in 0.74 s on the first call
and a median 0.095 s over three warm calls. These timings cover WAV reads
and analysis, excluding process startup, rendering and report publication.
Neither Torch nor Faster-Whisper was imported. Each pass flagged the
inserted replay. The inserted omission went undetected, as expected
without comparing spoken words. This small control set cannot establish
time saved on a full book.

## Persistent audio.cpp server · December 21, 2026

For the two matched readings above, audio.cpp 0.9.8 kept Qwen3-TTS 1.7B
Base Q8_0 v2 resident on the GTX 1080 Ti using Vulkan. Six offline requests
ran sequentially with one CPU thread, English, seed 342 and the full voice
reference and transcript. The server took 3.97 s to become ready. The first
pair took 29.87 s to synthesize. Preparing the voice prompt took 6.56 s on
the first request, then the remaining five requests hit the prompt cache.
All six WAVs matched their respective December 12 CLI outputs byte for byte.
The CLI launched separately for each passage and took 37.08 s for the pair.

The December 21 Faster-Qwen attempt stopped during startup after 12.58 s
when CPU Tctl reached 91.1°C (89°C cutoff, GPU 56°C). No retry ran.
The comparison uses the completed December 20 FP32 CUDA run. The reference,
transcript, passage hashes, seed and installed Faster-Qwen environment
versions matched. Both completed runs used the open case. Room temperature
was unrecorded.

| Measurement | audio.cpp server, Dec 21 | Faster-Qwen, Dec 20 |
|---|---:|---:|
| Audio per pair, s | 39.27 | 39.14 |
| Warm synthesis, s | 17.43 | 30.24 |
| Warm synthesis speed | 2.25× | 1.29× |
| Warm time with assembly and validated M4B export, s | 17.95 | 30.74 |
| Total time including startup and all three pairs, s | 70.97 | 107.71 |
| Peak device memory, MiB | 6,452 | 8,731 |
| Peak CPU Tctl / GPU, °C | 83.4 / 70 | 82.5 / 72 |
| Mean GPU board power, W | 158 | 150 |
| GPU board energy over all three pairs, Wh | 3.11 | 4.49 |

Warm times are medians of two passes after the first pair. Synthesis covers
server requests or Faster-Qwen token generation and decoding. The server
took 42% less warm synthesis time. Power and peaks cover each complete run.
Neither completed run recorded GPU thermal slowdown. These short runs on
different days cannot establish sustained temperatures or full-book speed.
Quantization and execution backend both differ. Archived Whisper checks on
matching WAVs passed the dialogue and showed the same Genevese/Genovese
difference in prose.

### Blind listening notes

In both level-matched pairs, A was audio.cpp and B was Faster-Qwen.
The listener thought A pronounced *Genevese* slightly better. B sounded
more serious in prose, with no clear preference for either tone.
In dialogue, the listener found A easier to follow and heard more vocal
inflection and stronger interaction between characters. B sounded more
serious and spooky. These observations cover one take per engine per
passage. The listener made no overall engine choice.

### Two-passage audio.cpp test · December 21, 2026

With the same Q8_0 v2 model and Vulkan settings, audio.cpp 0.9.8 rejected
the two passages at [the native batch endpoint](https://github.com/0xShug0/audio.cpp/blob/423d43fc/app/server/api.md#post-v1tasksbatch)
with HTTP 400 because this model lacks native offline batching. Even with
[`--parallel-jobs`](https://github.com/0xShug0/audio.cpp/blob/423d43fc/app/server/README.md#experimental-parallel-model-slots),
the loaded Qwen3-TTS model reported `max_parallel_slots=1`.

After one prose warm-up, the same server generated 39.27 s of audio in
16.96 s with sequential speech requests. Submitting both requests together
took 17.72 s. Two scheduler samples showed one active request and one
queued. Both pairs matched the previous server WAVs byte for byte. One
pass per method cannot establish a repeatable timing difference. This
tested queueing only. The whole trial peaked at 72.4°C CPU Tctl and 69°C
GPU with at least 4,965 MiB of sampled free VRAM and no GPU thermal slowdown.

## Labeled chapter comparison · December 21, 2026

On the GTX 1080 Ti, audio.cpp used **38% less synthesis time on the first
pass** through eight new readings. This was a performance and recovery
trial. Narration preference remains open.

### Inputs and timing

*The Lighthouse Bell* is a 470-word original fantasy chapter with dialogue,
a storm, grief and humour. Seven paragraphs were split with Audio-Star's
continuous context option and a 450-character limit. The eighth passage
was the 58-word `samples/pronunciation.txt`. Both runtimes used the same
texts, bundled literary narrator WAV and transcript, English, seed 342 per
request, natural pace and 24 kHz mono output. All input hashes matched.
Text conditioning, sampling implementations, precision and backend differ.

| Measurement | audio.cpp 0.9.8 Q8_0 v2 Vulkan | Faster-Qwen 0.5.4 FP32 CUDA |
|---|---:|---:|
| Audio before chapter padding, s | 163.22 | 161.42 |
| First-pass synthesis, s | 77.22 | 125.24 |
| First-pass synthesis speed | 2.11× | 1.29× |
| Story after adding pauses, s | 146.80 | 144.73 |
| Story pace, words per minute | 192 | 195 |
| Full test including pronunciation and pauses, s | 166.82 | 165.02 |
| Monitored process duration, s | 910.04 | 142.29 |
| Peak CPU Tctl / GPU, °C | 78.8 / 74 | 75.4 / 72 |
| Peak device memory, MiB | 5,989 | 8,809 |
| Minimum sampled free VRAM, MiB | 5,169 | 2,349 |
| Average GPU board power, W | 194 | 153 |
| Estimated GPU Wh per audio hour | 85.5 | 135.3 |

First-pass times cover eight server requests including initial voice
processing, or token generation (118.75 s) and staged decode (6.49 s).
They exclude setup, assembly, checks and export. Server readiness took
2.01 s. Faster-Qwen talker and decoder setup took 12.30 s together.
Following an earlier startup temperature cutoff, the new Faster-Qwen worker
ran once with affinity limited to two cores, a single compute thread and
stricter starting temperatures. This may affect timing. The audio.cpp
server used one GGML thread. Both used the open case with unknown ambient
temperature. No production environment or cooling settings changed.

The power, energy and peak readings cover each entire run. Only audio.cpp
ran for 15 minutes. It averaged higher board power and spent less time
generating each minute of audio. Different run lengths and startup costs
limit the comparison. These readings include desktop GPU load, exclude
the rest of the PC and cannot establish which runtime runs cooler over a
book. Neither run triggered a temperature guard or GPU thermal slowdown.

### Sustained generation

One persistent offline server processed 101 consecutive requests in
907.51 s, producing 34 min 24 s of audio from the same eight inputs.
The first pass and 11 further complete passes were followed by five
more passages. The 11 warm passes took a median 71.23 s (70.67–71.32 s),
or 2.29× real time. All 93 repeated WAVs matched the corresponding
first recordings byte for byte. The voice prompt cache hit 100 times.
Server resident memory after each request remained at 2,413 MiB after
the first pass. Comparing seconds 110–230 with the last two minutes
before shutdown, median device usage moved from 5,413 to 5,419 MiB and
median GPU temperature from 73°C to 72°C. New texts or longer chapters
may behave differently.

### Quality and packaging

- Both 64 kbps M4Bs passed full decode, chapter, timing and JSON/VTT
  checks. Each contained the story and a separate pronunciation chapter.
  All 16 segment WAVs were preserved in order in the assembled PCM.
  The six joins per story had 0.45 s added silence. Including the quiet
  edges below roughly −55 dBFS, gaps ranged from 0.47 to 0.51 s.
- No full-scale samples, suspected replays, level outliers or long-pause
  warnings were detected. Fresh English Whisper large-v3 checks (CUDA,
  beam 3) rated six passages per engine as matching and two as minor.
  Both produced *Genovese* and *Siobhan* for *Genevese* and *Siobhán* in
  recognition. In scene four, Whisper wrote *harbor* for *harbour* on
  audio.cpp and *boat* for *boats* on Faster-Qwen. No inserted or deleted
  word spans were flagged. Listen to confirm the plural and pronunciation.
- The local Qwen speaker encoder gave similar median cosine similarity to
  the narrator across the seven story passages (0.9935 vs 0.9934). This
  is a consistency check using the model family's own encoder. It cannot
  establish identity, expressiveness or listener preference. Scene three
  lasted 20.97 s vs 17.33 s and scene five had the lowest audio.cpp
  reference similarity. The labeled player includes all scene starts,
  optional lead-in and source text. Listening levels are matched per
  chapter using attenuation only. M4B downloads retain original levels.

### Recovery and optional optimization

The isolated waveform adapter used Audio-Star's chapter renderer. A forced
server exit two seconds into passage three left two valid WAVs and an
unfinished chapter. A fresh server reused both WAVs without rewriting them,
rendered five passages and produced a byte-identical 146.80 s chapter.
Reopening it needed no synthesis. Recovery peaked at 83.6°C CPU Tctl and
71°C GPU. This tested segment recovery with the same engine and fixed seed.
It did not exercise desktop delivery, a reboot or a mid-book engine change.

A separate [packed projections](https://github.com/0xShug0/audio.cpp/blob/423d43fc/docs/models/qwen3_tts.md)
trial changed only `qwen3_tts.packed_projections=true`. All six WAVs for
scenes one and two matched. Two warm pairs took 18.41 and 18.47 s against
a median 18.96 s for the same warm pair in the sustained test. This small
difference came from separate runs with different starting temperatures.
No production setting changed.

### Labeled listening feedback

The listener heard a change in Faster-Qwen's voice or level in scenes
three and five. These were its two lowest reference similarity scores
(0.9785 and 0.9806, compared with 0.9933–0.9940 for the other five story
passages). Scene three was the loudest at −24.7 LUFS, 2.9 LU above
scene four. Scene five measured −27.9 LUFS, just 0.3 LU below scene
four. Level alone does not explain both observations. The chapter median
hid the two deviations. These scores are specific to these readings.

The listener heard roughly half a second of typing-like noise before
audio.cpp's pronunciation passage and reported no missing audio. The
saved segment contains brief high-frequency bursts around 0.03, 0.16,
0.27 and 0.40 s, followed by a quiet gap before speech near 1.05 s.
All 12 fixed-seed WAVs were identical. The preceding chapter ends in
450 ms of digital silence. The player preserves the opening after gain
matching, and the decoded M4B has the same peaks. This places the sound
before chapter assembly. Its origin and prevalence with other seeds
remain unknown. The automated checks did not flag it.

### Cost of reviewing passage openings · December 21, 2026

Offline prototypes ran against saved samples only. No new narration,
production checks or automatic audio edits were enabled.

| CPU check | Measured work | Estimated extra time for 20 audio hours |
|---|---:|---:|
| Leading noise, including cached WAV read | 0.356 ms per opening | 1.3 s |
| Speaker encoder, first five seconds | 1.19 s per 16 passages | 4 min 27 s |
| Speaker encoder, full passages | 5.99 s per 16 passages | 22 min 13 s |

Estimates assume the 16 chapter-study recordings' average length (20.29 s),
one worker per book and sequential checks. Speaker timings are medians
of three warm runs using one CPU compute thread. Add 3.78 s once for
imports, loading the local Qwen speaker encoder and encoding the reference,
included in the estimates. Peak worker RAM was about 1 GiB and CPU Tctl
peaked at 74.9°C. Repeated file reads may benefit from the OS cache.
The Qwen Python environment would need to remain available for this check.

Both speaker checks ranked Faster-Qwen scenes three and five lowest. None
of 16 additional archived comparison files scored as low. Turning down
three test clips by 6 dB shifted their scores without changing that ranking.
This is a small retrospective sample without a validated cutoff. Checking
only the opening can miss later changes. An advisory ranking for listening
is more defensible than automatic regeneration.

The noise prototype looked for a weak, sharp, high-frequency burst near the
start of the first two seconds followed by at least 250 ms of quiet before
speech. Only audio.cpp scene eight triggered among 37 distinct sample
openings, including the example used to design the rule. Median compute
time in memory was 0.046 ms per clip. Tests with 15 sample backgrounds
caught all 30 isolated single and triple click controls. They missed very
soft clicks and clicks adjacent to speech. Silence, quiet speech fragments
and a soft consonant control produced no flags. Nine of 15 isolated
noise bursts were also flagged. One real example cannot establish accuracy
on books. Preserve the original clip and flag the location for review.

## Audio.cpp profile validation · December 21, 2026

The `audio-cpp` profile passed the bundled two-chapter validation
on Linux with the GTX 1080 Ti, side glass removed, portable audio.cpp
0.9.8, Vulkan and the pinned Q8_0 v2 model. The guarded run kept the
worker on two CPU cores. It reused the first chapter unchanged after the
intentional interruption, then exported and validated 18.39 s of audio
with chapter markers, synchronized JSON and WebVTT. Both acoustic checks
passed without listening warnings. The final run peaked at 76.5°C CPU
Tctl and 64°C GPU, with 5,249 MiB of free device memory at minimum.
Startup, interruption, reloading and export dominate this small sample.
Use the [longer comparison](#labeled-chapter-comparison--december-21-2026)
for synthesis timings.

The companion's queue worker also rendered the original prose and dialogue
samples using the new profile. Both segment WAVs matched the persistent
server benchmark byte for byte. A local mock receiver verified the M4B,
synchronized JSON, VTT and metadata. A second plan skipped the completed
sample. No real book, queue or remote library was used. A separate named
job recognized both completed sample chapters without new synthesis.
