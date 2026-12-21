"""Local-only hardware inventory. No downloads, TTS initialization or adapter imports."""
from __future__ import annotations

import csv
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


PACKAGES = ("numpy", "soundfile", "ebooklib", "beautifulsoup4", "torch", "torchaudio",
            "kokoro", "pocket-tts", "faster-qwen3-tts", "qwen-tts", "qwen-tts-hf",
            "voxcpm", "faster-whisper", "ctranslate2", "transformers", "scipy")
MODELS = ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
          "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "hexgrad/Kokoro-82M",
          "kyutai/pocket-tts", "kyutai/pocket-tts-without-voice-cloning",
          "openbmb/VoxCPM2", "audio-cpp/audio.cpp-gguf", "Systran/faster-whisper-large-v3")


def weight_files():
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.getenv("HF_HOME", cache / "huggingface"))
    hub = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", home / "hub")))
    return [model for model in MODELS
            if any(p.suffix in (".safetensors", ".bin", ".pth", ".gguf", ".pt") and p.is_file()
                   for p in (hub / ("models--" + model.replace("/", "--")) / "snapshots").glob("*/**/*"))]


def system_info():
    cpu, ram = platform.processor() or platform.machine(), None
    try:
        if sys.platform == "linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.partition(":")[2].strip()
                    break
        if os.name == "nt":
            import ctypes
            buf = ctypes.create_string_buffer(64)
            ctypes.c_uint32.from_buffer(buf).value = 64
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(buf):
                ram = ctypes.c_uint64.from_buffer(buf, 8).value
        else:
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        pass
    return {"os": platform.system(), "architecture": platform.machine(), "cpu": cpu,
            "threads": os.cpu_count(), "ram_mib": ram // 2**20 if ram else None}


def nvidia_devices():
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free,memory.used",
            "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        return [{"index": int(i), "name": name, "driver": driver, "total_mib": int(total),
                 "free_mib": int(free), "used_mib": int(used)}
                for i, name, driver, total, free, used in csv.reader(result.splitlines(), skipinitialspace=True)]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def probe():
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    data = {"python": platform.python_version(), "packages": packages, "accelerators": [],
            "cuda_build": None, "rocm_build": None}
    if "torch" not in packages:
        return data
    try:
        import torch
        data.update(cuda_build=torch.version.cuda, rocm_build=torch.version.hip)
        for device, backend in (("cuda", torch.cuda), ("mps", getattr(torch.backends, "mps", None)),
                                ("xpu", getattr(torch, "xpu", None))):
            if not backend or not backend.is_available():
                continue
            label = "rocm" if device == "cuda" and torch.version.hip else device
            info = {"backend": label, "tested_precision": []}
            data["accelerators"].append(info)
            if device == "cuda":
                info["name"] = backend.get_device_name()
                info["free_mib"], info["total_mib"] = [v // 2**20 for v in backend.mem_get_info()]
                if label == "cuda":
                    info["compute_capability"] = ".".join(map(str, backend.get_device_capability()))
                    try:
                        info["native_bfloat16"] = backend.is_bf16_supported(including_emulation=False)
                    except (AttributeError, TypeError):
                        info["native_bfloat16"] = None
                else:
                    info["architecture"] = getattr(backend.get_device_properties(0), "gcnArchName", None)
            elif device == "xpu":
                info["name"] = backend.get_device_name()
            for dtype in ("float32", "float16", "bfloat16"):
                try:
                    x = torch.ones((4, 4), device=device, dtype=getattr(torch, dtype))
                    if (x @ x).cpu()[0, 0].item() == 4:
                        info["tested_precision"].append(dtype)
                except (RuntimeError, TypeError, NotImplementedError):
                    continue
    except Exception as exc:
        data["probe_error"] = type(exc).__name__
    return data


def inventory(python, profile=None):
    data = {"schema": 1, "system": system_info(), "nvidia": nvidia_devices(),
            "tools": {name: bool(shutil.which(name)) for name in ("ffmpeg", "ffprobe", "nvidia-smi", "vulkaninfo")},
            "cached_weight_candidates": weight_files(), "runtime": None, "issues": []}
    issues = data["issues"]
    if profile:
        data.update(profile=profile.name, environment=profile.environment, engine=profile.engine,
                    support=profile.support)
        if profile.engine == "qwen-cpp":
            from cli_options import render_parser
            import qwen_cpp
            try:
                args = render_parser().parse_args(profile.flags())
                qwen_cpp.paths(args)
                if not args.qwen_reference or not args.qwen_reference.is_file():
                    issues.append("Missing Qwen reference WAV.")
                elif not (args.qwen_reference_text or args.qwen_reference.with_suffix(".txt")).is_file():
                    issues.append("Missing Qwen reference transcript.")
            except (OSError, ValueError) as exc:
                issues.append(str(exc))
    if python.is_file():
        try:
            result = subprocess.run([str(python), str(Path(__file__).resolve())], timeout=45,
                                    check=True, capture_output=True, text=True)
            data["runtime"] = json.loads(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            issues.append("Runtime probe failed. Check the selected Python environment.")
    else:
        issues.append("Selected Python environment is missing. Install its requirements first.")
    for tool in ("ffmpeg", "ffprobe"):
        if not data["tools"][tool]:
            issues.append(f"Missing {tool} on PATH.")
    runtime = data["runtime"]
    if runtime:
        if "probe_error" in runtime:
            issues.append("PyTorch hardware probe failed: " + runtime["probe_error"])
        required = list(PACKAGES[:4])
        if profile:
            if profile.options.get("audio_checks"):
                required.append("scipy")
            pkg = {"kokoro": "kokoro", "pocket": "pocket-tts", "vox": "voxcpm",
                   "qwen": "faster-qwen3-tts" if profile.options.get("fast") else "qwen-tts"}
            if profile.engine in pkg:
                required.append(pkg[profile.engine])
            if profile.options.get("fast"):
                required.append("qwen-tts-hf")
            if profile.engine in pkg and profile.options.get("device") == "cuda":
                dtype = profile.options.get("qwen_dtype", profile.options.get("vox_dtype", "auto"))
                if not any(x["backend"] == "cuda" and (dtype == "auto" or dtype in x["tested_precision"])
                           and (dtype != "bfloat16" or x.get("native_bfloat16") is not False)
                           for x in runtime["accelerators"]):
                    issues.append("Requested CUDA configuration did not pass the PyTorch probe.")
        missing = sorted(set(required) - runtime["packages"].keys())
        if missing:
            issues.append("Missing packages: " + ", ".join(missing))
    return data


def doctor(python, profile, argv):
    from cli_options import tool_parser
    parser = tool_parser("--doctor")
    args = parser.parse_args(argv)
    data = inventory(python, profile)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    host = data["system"]
    print(f"{host['os']} {host['architecture']} • {host['cpu']} • {host['threads']} threads • {host['ram_mib']} MiB RAM")
    if profile:
        print(f"{profile.name} ({profile.support}) • {profile.engine} • {profile.environment}")
    for gpu in data["nvidia"]:
        print(f"{gpu['name']} • {gpu['free_mib']} / {gpu['total_mib']} MiB free • driver {gpu['driver']}")
    if data["runtime"]:
        rt = data["runtime"]
        print(f"Python {rt['python']} • CUDA build {rt['cuda_build'] or 'unavailable'} "
              f"• ROCm build {rt['rocm_build'] or 'unavailable'}")
        for device in rt["accelerators"]:
            precision = ", ".join(device["tested_precision"]) or "none passed"
            print(f"{device['backend'].upper()} matrix test • {precision}")
            if "compute_capability" in device:
                native = {True: "yes", False: "no", None: "unknown"}[device.get("native_bfloat16")]
                print(f"  Compute capability {device['compute_capability']} • native BF16 {native}")
        if not rt["accelerators"]:
            print("No PyTorch accelerator detected in this environment.")
        print("Packages:", ", ".join(f"{k} {v}" for k, v in rt["packages"].items()) or "none detected")
    print("Tools:", ", ".join(name for name, found in data["tools"].items() if found) or "none detected")
    print("Local weight files:", ", ".join(data["cached_weight_candidates"]) or "none detected")
    for issue in data["issues"]:
        print("Warning:", issue)
    print("Small matrix operations and cache files do not establish model compatibility. Run --validate to test a profile.")
    return 0


if __name__ == "__main__":
    print(json.dumps(probe()))
