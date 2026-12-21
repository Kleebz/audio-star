"""Local profile snapshots for managed renders. No installation or network access."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from profile_cli import ROOT, SHORT_NAME, load_profile

STATE = ROOT / ".cache" / "audio-star-environments"
# Bump only for incompatible synthesis changes. Presentation and export edits
# must not invalidate audio.
COMPATIBILITY = 1
PACKAGES = ("torch", "torchaudio", "transformers", "tokenizers", "numpy", "soundfile",
            "qwen-tts", "faster-qwen3-tts", "qwen-tts-hf", "kokoro", "voxcpm",
            "pocket-tts", "huggingface-hub", "ebooklib", "beautifulsoup4", "accelerate")
AUDIT_PACKAGES = ("faster-whisper", "ctranslate2", "scipy", "numpy", "soundfile")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(json.dumps(data, indent=2).encode())
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def probe(audit=False):
    packages = {}
    for name in AUDIT_PACKAGES if audit else PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return dict(python=sys.executable, version=platform.python_version(), packages=packages)


def inventory(python, audit=False):
    if not Path(python).is_file():
        raise ValueError(f"Missing saved interpreter {python}. Restore the original environment.")
    # The desktop app enters via ../audio-star/.venv. A probe records the
    # invocation path verbatim, so use the pinned spelling even for that venv.
    if str(python) == sys.executable:
        return probe(audit)
    cmd = [str(python), "-B", str(Path(__file__).resolve()), "probe-audit" if audit else "probe"]
    return json.loads(subprocess.check_output(cmd, text=True, timeout=30))


def revision(model):
    if not model:
        return None
    base = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.getenv("HF_HOME", base / "huggingface"))
    cache = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", home / "hub")))
    folder = cache / ("models--" + model.replace("/", "--"))
    ref = folder / "refs" / "main"
    if ref.is_file():
        commit = ref.read_text().strip()
        if commit and (folder / "snapshots" / commit).is_dir():
            return commit
    return None


def fingerprints(flags):
    from cli_options import render_parser
    args = render_parser().parse_args(flags)
    paths = [args.pronunciations, args.adapter, args.qwen_reference, args.vox_reference_text, args.fish_reference_text]
    if args.qwen_reference:
        paths.append(args.qwen_reference_text or args.qwen_reference.with_suffix(".txt"))
    if args.engine in ("vox", "fish") and args.voice:
        paths.append(Path(args.voice))
        if args.engine == "fish" and not args.fish_reference_text:
            paths.append(Path(args.voice).with_suffix(".txt"))
    values = {}
    for p in paths:
        if p:
            with p.open("rb") as f:
                values[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
    return values


def dependencies(flags, python):
    """Resolve model references from the local hub, without importing a TTS engine."""
    from cli_options import render_parser
    args = render_parser().parse_args(flags)
    result = {}
    if args.engine == "qwen":
        variant = "Base" if args.qwen_reference else "CustomVoice"
        model = f"Qwen/Qwen3-TTS-12Hz-{args.qwen_size.upper()}-{variant}"
        result.update(model=model, revision=revision(model))
    if args.engine == "qwen-cpp":
        import qwen_cpp
        result["audio_cpp"] = qwen_cpp.resolve(args).identity()
    if args.audit:
        candidates = [Path(python), ROOT / ".venv-audit/bin/python", ROOT / ".venv/bin/python"]
        verifier = None
        for candidate in candidates:
            if candidate.is_file():
                runtime = inventory(candidate, True)
                if "faster-whisper" in runtime["packages"]:
                    verifier = runtime
                    break
        model = args.audit_model or "large-v3"
        result["audit"] = dict(model=model, revision=revision("Systran/faster-whisper-" + model),
                               runtime=verifier)
    elif args.audio_checks:
        result["audio_checks"] = {"scipy": inventory(python, True)["packages"].get("scipy")}
    return result


def whisper_flags(flags):
    # Keep the previous option position for unpinned desktop queue digests.
    if "--audio-checks" not in flags:
        raise ValueError("This profile does not use acoustic checks.")
    return ["--audit" if f == "--audio-checks" else f for f in flags if f != "--no-audit"]


def snapshot(selector, *, full_audit=False):
    profile = load_profile(selector)
    flags = profile.flags()
    if full_audit:
        flags = whisper_flags(flags)
    dependencies_found = dependencies(flags, profile.python)
    if profile.engine == "qwen" and not dependencies_found["revision"]:
        raise ValueError("No offline Qwen revision found. Restore the weights before saving this profile.")
    if "audit" in dependencies_found and not dependencies_found["audit"]["runtime"]:
        raise ValueError("No offline verifier installed. Restore the audit environment.")
    return dict(selector=selector, compatibility=COMPATIBILITY, flags=flags,
                runtime=inventory(profile.python), assets=fingerprints(flags),
                dependencies=dependencies_found)


def check(pin):
    if pin["compatibility"] != COMPATIBILITY:
        raise ValueError("Incompatible Audio-Star release. Restore the saved release.")
    python = pin["runtime"]["python"]
    if inventory(python) != pin["runtime"]:
        raise ValueError("Saved runtime packages changed. Restore the saved environment.")
    flags = pin["flags"]
    if fingerprints(flags) != pin["assets"]:
        raise ValueError("Saved narrator, transcript or adapter changed. Restore the original files.")
    if dependencies(flags, python) != pin["dependencies"]:
        raise ValueError("Saved model revision or verifier changed. Restore the original environment.")
    return python, flags


def receipt(settings, audit_python, args):
    """Track resolved inputs separately from pre-existing cache keys and sync files."""
    keys = ("engine", "engine_version", "model", "device", "precision", "decoder",
            "text_mode", "voice", "speed", "lang", "sample_rate", "chunk_chars", "continuous_context",
            "reference", "voice_files", "cache_version", "paragraph_pause", "sentence_pause", "unwrap")
    synthesis = {k: settings[k] for k in keys if k in settings}
    synthesis.update(compatibility=COMPATIBILITY, runtime=probe())
    if settings["engine"] == "qwen-cpp":
        synthesis.update(audio_cpp=settings["audio_cpp"], revision=settings["audio_cpp"]["revision"])
    else:
        synthesis["revision"] = revision(settings.get("model")) if settings["engine"] != "fish" else None
    if settings.get("reference_text"):
        synthesis["transcript_sha256"] = hashlib.sha256(settings["reference_text"].encode()).hexdigest()
    audit = None
    if args.audit:
        model = args.audit_model or "large-v3"
        audit = dict(runtime=inventory(shutil.which(str(audit_python)) or audit_python, True),
                     model=model, revision=revision("Systran/faster-whisper-" + model),
                     device=args.audit_device or "auto", language=getattr(args, "audit_language", None))
    elif args.audio_checks:
        audit = dict(mode="audio-checks", device="cpu", scipy=metadata.version("scipy"))
    return dict(synthesis=synthesis, audit=audit,
                export=dict(format=args.format, bitrate=args.bitrate, split=args.split,
                            sync=args.sync_text, readalong=args.readalong_epub))


def compatible(old, current):
    if old["synthesis"] != current["synthesis"]:
        raise ValueError("Synthesis environment differs from the saved receipt. Restore the original "
                         "interpreter, packages and weights or use a separate cache and output.")


def defaults():
    path = STATE / "defaults.json"
    return read(path) if path.exists() else {}


def production():
    return defaults().get("production")


def launch(argv):
    """Use the promoted snapshot for an ordinary, unnamed launcher command."""
    pin = production()
    if not pin:
        raise ValueError("Missing production snapshot. Choose an explicit --profile.")
    options = argv[:argv.index("--")] if "--" in argv else argv
    if "--doctor" in options or "--validate" in options:
        from profile_cli import dispatch
        # Doctor must work even if the saved interpreter or assets are missing.
        if "--validate" in options:
            python, flags = check(pin)
            profile = load_profile(pin["selector"])
            if str(profile.python) != python or profile.flags() != flags:
                raise ValueError("Profile changed since promotion. Use --profile to test the edited version.")
        return dispatch(["--profile", pin["selector"], *argv])
    if any(arg.split("=")[0] == "--engine" for arg in options):
        raise ValueError("Choose --profile to change the production engine and runtime together.")
    python, flags = check(pin)
    narrator = os.getenv("AUDIOSTAR_NARRATOR")
    if narrator and any(flag.startswith("--qwen-reference=") for flag in flags):
        flags = [*flags, "--qwen-reference", narrator]
    os.execv(python, [python, str(ROOT / "audiobook.py"), *flags, *argv])


def promote(selector=None):
    previous = defaults()
    candidate = snapshot(selector) if selector else previous.get("previous")
    if not candidate:
        raise ValueError("No previous environment saved.")
    check(candidate)
    if not previous and selector and selector != "gtx-1080-ti":
        # Keep an explicit way back to the original launcher default when available.
        try:
            previous = {"production": snapshot("gtx-1080-ti")}
        except (OSError, ValueError):
            pass
    if previous.get("production") == candidate:
        return
    save(STATE / "defaults.json", {"production": candidate, "previous": previous.get("production")})


def managed(name, selector, argv):
    if not SHORT_NAME.fullmatch(name):
        raise ValueError("Choose a short job name with letters, digits, underscores or dashes.")
    path = STATE / "jobs" / (name + ".json")
    actions = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    action = actions.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--cache-status", action="store_true")
    action.add_argument("--regen-chapter", type=int)
    action.add_argument("--accept-chapter", type=int)
    actions.add_argument("--chapter-pronunciations")
    action_args, argv = actions.parse_known_args(argv)
    extra = []
    for key, value in vars(action_args).items():
        if value is not None and value is not False:
            extra.append("--" + key.replace("_", "-"))
            if value is not True:
                extra.append(str(value))
    new_job = not path.exists()
    if not new_job:
        spec = read(path)
        if selector and selector != spec["pin"]["selector"]:
            raise ValueError("Job already has a saved profile. Use a new job name for another edition.")
        if argv and argv != spec["args"]:
            raise ValueError("Job arguments changed. Resume using just --job NAME.")
    else:
        if not argv:
            raise ValueError("A new job needs a source file or --batch directory.")
        allowed = {"--out", "--cache-dir", "--batch", "--fail-fast", "--cooldown", "--bitrate",
                   "--library-layout", "--keep-cache", "--compact-cache", "--readalong-epub"}
        if any(a.startswith("-") and a.split("=")[0] not in allowed for a in argv):
            raise ValueError("Set narration and audit options in the managed job's offline profile.")
        pin = snapshot(selector) if selector else production() or snapshot("gtx-1080-ti")
        from cli_options import render_parser
        args = render_parser().parse_args([*pin["flags"], *argv])
        if bool(args.input) == bool(args.batch):
            raise ValueError("Choose one source file or one batch directory.")
        spec = dict(pin=pin, cwd=str(Path.cwd()), args=argv)
    python, flags = check(spec["pin"])
    if new_job:
        # Two simultaneous invocations may never replace each other's pin.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / "job"
            save(temp, spec)
            os.link(temp, path)
    return subprocess.call([python, str(ROOT / "audiobook.py"), *flags, *spec["args"], *extra, "--offline"],
                           cwd=spec["cwd"])


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    if argv[:1] == ["launch"]:
        try:
            return launch(argv[1:])
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
            parser.error(str(exc))
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--promote", metavar="PROFILE")
    actions.add_argument("--rollback", action="store_true")
    actions.add_argument("--status", action="store_true")
    actions.add_argument("--job", metavar="NAME")
    parser.add_argument("--profile")
    args, rest = parser.parse_known_args(argv)
    try:
        if args.job:
            return managed(args.job, args.profile, rest)
        if rest or args.profile:
            parser.error("Only --job accepts render arguments.")
        if args.promote or args.rollback:
            promote(args.promote)
        for key in ("production", "previous"):
            pin = defaults().get(key)
            print(key, pin["selector"] if pin else "(unset)")
        for path in sorted((STATE / "jobs").glob("*.json")):
            print("job", path.stem, read(path)["pin"]["selector"])
        return 0
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    if sys.argv[1:] in (["probe"], ["probe-audit"]):
        print(json.dumps(probe(sys.argv[1] == "probe-audit")))
    else:
        raise SystemExit(main(sys.argv[1:]))
