# Troubleshooting local profiles

| Symptom | First check |
| --- | --- |
| Missing interpreter or wrong packages | Run `python3 audiobook.py --profile NAME --doctor`. Check the profile's environment and any Qwen environment overrides. Install dependencies there. |
| GPU listed but no usable accelerator | Compare driver, PyTorch build and the tested kernels. Check device visibility and the engine's supported backends. Confirm the resolved device in the sample report. |
| First render cannot find weights | Verify model and voice licenses, network access and free disk space. Allow the first download with `--no-offline` only when intended. Cache detection alone is preliminary. |
| Audit dependencies missing | Install `requirements-audit.txt` separately. Use `--audit-python PATH` for a book or try `--no-audit` to isolate synthesis. |
| Out of memory | Close competing processes and retry with the same settings. Test a smaller model or shorter chunks in a new profile and separate output before abandoning checkpoints. |
| Profile works on another system | Check paths, installed weights, local helper dependencies and runtime revisions. Settings in a TOML file cannot install GPU kernels. |
| Validation fails | Read `local.log` in the printed run folder. The first interruption is deliberate. Inspect the failing stage in `report.json`. |
| Output already exists | Keep the original. Use `--out out_trial` for an alternative edition, or restore the original synthesis settings to resume. |
| Unknown setting | Use underscore names from [profile_cli.py](../profile_cli.py). Keep actions such as chapter selection, cache deletion and validation on the CLI. |

For help share the failing stage, profile settings, exact software versions
and a sanitized sample report. Protect private filenames, book text, voice
recordings, credentials and logs.
