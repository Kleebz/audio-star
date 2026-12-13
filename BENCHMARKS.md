# Local narration comparison · December 12, 2026

**Launcher default since December 13, 2026 — Faster-Qwen 1.7B, 64 kbps AAC.** On a GTX 1080 Ti, changing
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
