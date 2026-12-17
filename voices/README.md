# Bundled narrator reference

For a new narrator, follow [Voice cloning and excerpt selection](../docs/VOICE_CLONING.md).

`american-literary.wav` is an original synthetic narrator generated locally
with Qwen3-TTS 12Hz 1.7B VoiceDesign in FP32, using GPU generation and CPU
waveform decoding. It was selected in listening tests as the default voice
for the quality-first launcher. It is not a recording or clone of a real
voice actor. The exact original transcript and voice-design prompt are in
the adjacent `.txt` and `.style.txt` files.
The selected recording was checked with local Whisper large-v3: all 40
transcript words matched (ignoring punctuation and capitalization).

SHA-256 of the selected WAV:

```text
cae7bfd9d818d4c33889baf7e04f4ce9c5de7e767561901e249cdc8a0b196e29
```

Do not regenerate this file for every chapter; Qwen Base uses it as a stable
reference. To use another synthetic or consented voice, put its WAV and the
matching spoken transcript in this directory (or elsewhere) and pass
`--qwen-reference path/to/voice.wav` to `render_book.sh`. Additional custom
voice files are ignored by Git by default.
