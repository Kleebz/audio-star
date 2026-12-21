"""Standard-library bootstrap for portable profiles, diagnostics and validation."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parent
BUILTINS = {"adapter-example", "audio-cpp", "gtx-1080-ti", "kokoro-cpu", "qwen-auto"}
SHORT_NAME = re.compile(r"[A-Za-z0-9_-]+")
ENGINES = {"qwen", "qwen-cpp", "kokoro", "pocket", "vox", "fish", "adapter"}
BOOLEAN = {"audit", "audio_checks", "continuous_context", "offline", "fast", "sync_text"}
OPTIONS = {
    "voice", "lang", "speed", "style", "device", "bitrate", "chunk_chars", "paragraph_pause",
    "sentence_pause", "audit_device", "audit_model", "audit_language", "qwen_dtype", "qwen_size", "qwen_decoder",
    "qwen_reference", "qwen_reference_text", "qwen_base_text_mode", "vox_dtype", "vox_reference_text",
    "audiocpp", "fish_model", "fish_backend", "fish_reference_text", "fish_seed",
    "adapter", "adapter_rate", "adapter_model", "audiocpp_server", "qwen_gguf",
}
PATHS = {"qwen_reference", "qwen_reference_text", "vox_reference_text", "audiocpp",
         "fish_model", "fish_reference_text", "adapter", "audiocpp_server", "qwen_gguf"}


def interpreter(folder):
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


@dataclass(frozen=True)
class Profile:
    name: str
    engine: str
    environment: str
    support: str
    options: dict

    @property
    def python(self):
        if self.environment == "current":
            return Path(sys.executable)
        if self.engine == "qwen" and os.getenv("AUDIOSTAR_QWEN_PYTHON"):
            return Path(os.environ["AUDIOSTAR_QWEN_PYTHON"])
        return interpreter(ROOT / self.environment)

    def flags(self):
        flags = ["--engine", self.engine, "--library", "--format", "m4b", "--bitrate", "64",
                 "--sync-text", "--offline", "--out", str(ROOT / "out"),
                 "--cache-dir", str(ROOT / ".cache/audio-star-renders")]
        if self.engine == "qwen" and self.options.get("qwen_decoder") == "staged":
            flags.append("--compact-cache")
        else:
            flags.append("--keep-cache")
        for key, value in self.options.items():
            flag = key.replace("_", "-")
            if key in BOOLEAN:
                flags.append(("--" if value else "--no-") + flag)
                continue
            if key in PATHS or (key == "voice" and self.engine in {"vox", "fish"}):
                value = str(ROOT / Path(value).expanduser())
                if key == "qwen_reference":
                    value = os.environ.get("AUDIOSTAR_NARRATOR") or value
            flags.append(f"--{flag}={value}")
        return flags


def load_profile(name):
    # A new template must never silently change which narrator a short name selects.
    if SHORT_NAME.fullmatch(name):
        profiles = ROOT / "profiles"
        path = profiles / (name + ".toml")
        private = profiles / "private" / path.name
        if private.is_file():
            if path.is_file():
                raise ValueError(f"ambiguous profile {name!r}: specify profiles/{path.name} "
                                 f"or profiles/private/{path.name}")
            path = private
        elif not path.is_file():
            raise ValueError(f"profile {name!r} not found in profiles/ or profiles/private/")
    elif name.endswith(".toml"):
        path = Path(name).expanduser()
    else:
        raise ValueError("use a profile name or a .toml file")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = data.keys() - {"engine", "environment", "support", "options"}
    if unknown:
        raise ValueError(f"unknown profile fields: {sorted(unknown)}")
    engine = data.get("engine")
    if not isinstance(engine, str) or engine not in ENGINES:
        raise ValueError(f"profile engine must be one of {sorted(ENGINES)}")
    environment = data.get("environment", "current")
    if not isinstance(environment, str) or not re.fullmatch(r"current|\.venv[-_a-zA-Z0-9]*", environment):
        raise ValueError("environment must be current or a .venv directory name in this checkout")
    support = data.get("support", "experimental")
    if support not in ("maintainer-verified", "community-verified", "experimental"):
        raise ValueError("unknown support level")
    options = data.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("expected an [options] table")
    for key, value in options.items():
        if key in BOOLEAN:
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        elif key not in OPTIONS:
            raise ValueError(f"unknown profile option: {key}")
        elif type(value) not in (str, float, int) or (key in PATHS and not isinstance(value, str)):
            raise ValueError(f"invalid profile value for {key}")
    return Profile(path.stem, engine, environment, support, options)


def list_profiles(as_json):
    """Show selectors and engine names without exposing options or loading runtimes."""
    root = ROOT / "profiles"
    paths = [p for folder in (root, root / "private")
             for p in sorted(folder.glob("*.toml")) if p.is_file()]
    counts = Counter(p.stem for p in paths)
    rows = []
    for path in paths:
        name = path.stem
        builtin = path.parent == root and name in BUILTINS
        selector = (name if counts[name] == 1 and SHORT_NAME.fullmatch(name) and not name.startswith("-")
                    else path.relative_to(ROOT).as_posix())
        try:
            profile = load_profile(str(path))
            engine = profile.engine
            fast = engine == "qwen" and profile.options.get("fast", False)
        except (OSError, ValueError):
            # A broken local TOML file should neither hide other profiles nor
            # expose potentially private configuration in a parsing error.
            engine, fast = None, False
        rows.append({"name": name, "selector": selector, "engine": engine, "fast": fast,
                     "type": "built-in" if builtin else "private"})
    if as_json:
        print(json.dumps({"profiles": rows}, indent=2))
    elif not rows:
        print("No profiles found in profiles/ or profiles/private/.")
    else:
        width = max(len("PROFILE"), *(len(row["selector"]) for row in rows))
        print(f"{'PROFILE':<{width}}  {'ENGINE':<11}  TYPE")
        for row in rows:
            engine = "Faster-Qwen" if row["fast"] else (row["engine"] or "invalid").capitalize()
            print(f"{row['selector']:<{width}}  {engine:<11}  {row['type'].capitalize()}")
    return 0


def dispatch(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--profile")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list-profiles", action="store_true")
    group.add_argument("--doctor", action="store_true")
    group.add_argument("--validate", action="store_true")
    args, rest = parser.parse_known_args(argv)
    try:
        if args.list_profiles:
            from cli_options import tool_parser
            if args.profile is not None:
                parser.error("--list-profiles cannot be combined with --profile")
            return list_profiles(tool_parser("--list-profiles").parse_args(rest).json)
        profile = load_profile(args.profile) if args.profile else None
        python = profile.python if profile else Path(sys.executable)
        if args.doctor:
            from diagnostics import doctor
            return doctor(python, profile, rest)
        if not profile:
            parser.error("--validate requires --profile NAME")
        if not python.is_file():
            parser.error(f"Missing Python in {profile.environment}. Run --profile {args.profile} --doctor.")
        if args.validate:
            from validate_profile import validate
            return validate(profile, rest)
        if any(arg.split("=")[0] == "--engine" for arg in rest):
            parser.error("select the engine in the profile so it matches the runtime")
        command = [str(python), str(ROOT / "audiobook.py"), *profile.flags(), *rest]
        if os.name == "nt":
            return subprocess.call(command)
        os.execv(str(python), command)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(dispatch(sys.argv[1:]))
