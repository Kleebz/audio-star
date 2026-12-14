"""Check launcher profiles without importing either speech runtime."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("options, fast", [
    ([], True),
    (["--fast"], True),
    (["--no-fast", "--bitrate", "128"], False),
    (["--reuse-cpu-cache"], False),
    (["--qwen-decoder", "cpu"], False),
    (["--qwen-decoder=cpu"], False),
    (["--qwen-dtype", "float16"], False),
    (["--qwen-base-text-mode=full"], True),
    (["--qwen-base-text-mode", "streaming"], True),
    (["--qwen-size", "0.6b"], True),
])
def test_launcher_selects_matching_runtime(tmp_path, options, fast):
    launcher = tmp_path / "render_book.sh"
    shutil.copy(Path(__file__).parents[1] / launcher.name, launcher)
    for name in (".venv-qwen", ".venv-qwen-fast"):
        python = tmp_path / name / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$0" "$@"\n')
        python.chmod(0o755)

    env = os.environ.copy()
    env.pop("AUDIOSTAR_QWEN_PYTHON", None)
    lines = subprocess.check_output(["bash", str(launcher), "A Book.epub", *options],
                                    env=env, text=True).splitlines()
    assert Path(lines[0]).parents[1].name == (".venv-qwen-fast" if fast else ".venv-qwen")
    assert ("--fast" if fast else "--no-fast") in lines
    assert "--library" in lines
    assert lines[lines.index("--bitrate") + 1] == "64"
    assert lines[lines.index("A Book.epub") + 1:] == options
    profile = lines[:lines.index("A Book.epub")]
    if fast:
        assert "--qwen-base-text-mode" not in profile  # auto-resume or full
    else:
        assert profile[profile.index("--qwen-base-text-mode") + 1] == "streaming"
