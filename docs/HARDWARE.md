# Choosing a rendering profile

Start from the checkout root with Python 3.11 or 3.12. The doctor uses the
standard library and can run before installing the speech packages.

```sh
python3 audiobook.py --doctor --json
python3 audiobook.py --profile kokoro-cpu --doctor
python3 audiobook.py --profile qwen-auto --doctor --json
```

The first command inspects the current interpreter. The others inspect the
environment named in the profile. For a bare `--doctor` or `--validate`, the Bash launcher uses the
[promoted profile](ENVIRONMENTS.md) or `gtx-1080-ti` when unset. On Windows use `python` from
your activated environment or `py -3.12` in place of `python3`.

## Interpreting results

- `system` describes CPU, architecture, OS and RAM. `nvidia` lists physical
  devices visible to nvidia-smi, even when the environment lacks PyTorch.
- `runtime` contains the Python and package versions in the selected
  interpreter. `accelerators` reports the default PyTorch device per backend
  (CUDA, ROCm, MPS or XPU). Each tested precision completed a tiny matrix
  multiply. Emulation is possible. Check `native_bfloat16` separately on CUDA.
  A probe may briefly allocate device memory. No weights are loaded.
- `tools` describes command availability. Vulkan tooling alone cannot confirm a
  working Fish backend. `cached_weight_candidates` checks known Hugging Face
  snapshot directories for weight files. Tokenizers, codecs, voices and other
  files may still be missing. No network calls are needed for diagnostics.
- Investigate `issues` even when the command exits successfully. A missing
  environment produces a null runtime. Use preflight and validation to check
  dependencies, including the separate verifier if Whisper is enabled.

## Profiles

```sh
./render_book.sh --list-profiles
python3 audiobook.py --list-profiles --json
```

Use the first column as the value of `--profile` from the repository root.
The list reads configuration files without checking installed models or devices.
Run `--profile NAME --doctor` to check a particular environment.

JSON returns a `profiles` array with `name`, `selector`, `engine`, `fast` and
`type`. The selector includes a relative TOML path when a short name is
ambiguous or unavailable. Skip invalid entries (`engine: null`). Both formats
include private profile names, so review the output before sharing it.

| Name | Environment | Intended path | Evidence |
| --- | --- | --- | --- |
| gtx-1080-ti | .venv-qwen-fast | Faster-Qwen 1.7B, staged CUDA FP32, audio checks | Maintainer verified on Linux GTX 1080 Ti |
| [audio-cpp](INSTALL.md#qwen-via-audiocpp) | .venv | Qwen3-TTS 1.7B Base Q8_0 v2, persistent Vulkan server | Maintainer verified on Linux GTX 1080 Ti |
| kokoro-cpu | .venv | Kokoro af_heart, CPU, no audit | Two-chapter smoke test on Linux Ryzen 3900X |
| qwen-auto | .venv-qwen | Standard Qwen, auto device and precision, audio checks | Two-chapter smoke test on Linux GTX 1080 Ti, CUDA FP16 |
| adapter-example | .venv | Synthetic tone, CPU, no weights | Pipeline exercise only |

The support label applies to the documented combination. **Maintainer verified**
means the maintainer has run and reviewed it directly. **Community verified**
requires contributor evidence for that hardware and a reviewed report.
**Experimental** is the default for new or partially tested setups. A profile
label is a declaration. Check the evidence before recommending it.

The two Qwen sample runs passed automatic speech checks after a simulated
interruption. The Kokoro CPU and test-tone runs verified restart and export
without the optional speech audit. The test suite simulates ROCm, MPS and
XPU diagnostics. Those devices still need real hardware and listening trials.

Use the [installation instructions](INSTALL.md) for your engine.
On a CUDA machine install a PyTorch build appropriate for that card and driver.
The legacy Pascal wheel pins in the README apply to the maintainer's setup.
Test standard Qwen before experimenting with graph acceleration. The built-in
Torch paths select CPU or CUDA. ROCm, Apple Metal and Intel XPU require
independent validation and may need a [new adapter](ADDING_A_MODEL.md).
Fish has a separate audio.cpp backend. GPU support for Whisper is independent.

## Customize a machine

Create `profiles/private/` and copy a template to `profiles/private/my-pc.toml`.
Edit the copy. Select it with `--profile my-pc` or an explicit TOML path.
Short names search both `profiles/` and `profiles/private/`. If a name exists
in both places, use the full filename with its path or rename your copy.
Existing `profiles/local-*.toml` files still work under their original names.

Git ignores new files anywhere under `profiles/` except the public templates
listed in [the ignore rules](../.gitignore). Edits to tracked files can still
be committed. To contribute a template, remove personal details and add its
exact path to the public list. Keep private voices in `voices/private/`.

```toml
engine = "kokoro"
environment = ".venv"
support = "experimental"

[options]
device = "cpu"
voice = "af_heart"
bitrate = 64
audit = false
```

```sh
./render_book.sh --profile my-pc --doctor
./render_book.sh samples/book_pipeline_smoke.txt --profile my-pc --preflight
./render_book.sh --profile my-pc --validate
./render_book.sh "book.epub" --profile my-pc --bitrate 96
```

- `environment` names a virtual environment under the checkout or `current`
  for the interpreter starting the profile. Use the direct Python command
  for precise control over `current`. Repository-relative paths in profiles
  always start at the checkout root, including when the TOML lives elsewhere.
  CLI paths start at the calling directory. Review profiles and adapter code
  before use. A profile can select a local Python executable or adapter.
- Options mirror CLI names with underscores. Use true/false for `audio_checks`, `audit`,
  `continuous_context`, `fast`, `sync_text` and `offline`. See `OPTIONS` in
  [profile_cli.py](../profile_cli.py) for the full allowlist. Unknown keys fail.
  Use a separate environment and profile when switching engines or Qwen runtimes.
- Profiles start with library M4B, 64 kbps, sync text and offline mode.
  Staged Qwen uses compact caches. Other profiles retain WAV checkpoints.
  Pass individual CLI options to override the profile for a run. Qwen honors
  `AUDIOSTAR_NARRATOR` and `AUDIOSTAR_QWEN_PYTHON`. Clear these variables
  before sharing a reproduction. Model licenses and download terms vary.
- Keep the same synthesis options on resume. Choose a separate `--out`
  when comparing editions. See [optimization](OPTIMIZATION.md) and
  [validation](VALIDATION.md) before starting a full book.
