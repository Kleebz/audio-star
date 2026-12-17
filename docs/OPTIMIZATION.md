# Tune one machine

1. Run the [doctor](HARDWARE.md) and choose a local profile. Verify an
   existing engine first. Establish a [baseline](VALIDATION.md) on the
   same short book with a fixed voice and natural speed.
2. Change one setting per experiment. Record the software versions, actual
   device, model, precision, sample length and whether the audit ran.
   Repeat warm-cache trials in separate validation directories. Short runs
   include substantial startup cost.
3. Compare listening quality before speed. Use the prose and dialogue
   samples. Recheck after changing precision, model size or chunk length.
4. Test recovery and longer sequences before processing personal books.
   Leave space for lossless intermediates. Keep the original cache intact
   and use a separate output root when changing profiles.

## Qwen choices

- The standard Qwen profile uses automatic selection. Device detection can
  fall back to CPU. Verify the actual device in the validation report.
- Faster-Qwen in this repository requires staged CUDA and FP32. The two
  stages avoid holding the talker and waveform decoder in VRAM together.
  A smaller staged Base checkpoint can be selected with
  `qwen_size = "0.6b"`. It needs separate weights.
- For a newer card, test the standard runtime with supported precision
  before changing acceleration code. Treat a GPU kernel probe as preliminary
  evidence. Avoid hard-coding a universal VRAM threshold or projecting the
  maintainer's speed onto other cards.
- Changing AAC bitrate affects encoding and file size. It reuses synthesis
  checkpoints. Changing narrator, model, device or synthesis precision can
  require a new render.
