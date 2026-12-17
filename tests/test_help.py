"""A fresh checkout must explain how to start before it loads optional packages."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["bash", "python"])
def fresh_checkout(tmp_path, request):
    root = tmp_path / "checkout with spaces"
    root.mkdir()
    for name in ("audiobook.py", "cli_options.py", "render_book.sh"):
        shutil.copy(ROOT / name, root)
    if request.param == "bash":
        command = ["bash", str(root / "render_book.sh")]
    else:
        command = [sys.executable, "-S", str(root / "audiobook.py")]

    def run(*args):
        env = {**os.environ, "AUDIOSTAR_QWEN_PYTHON": str(tmp_path / "missing"),
               "PYTHONPATH": "", "PYTHONNOUSERSITE": "1", "NO_COLOR": "1"}
        result = subprocess.run([*command, *args], text=True, capture_output=True,
                                cwd=tmp_path, env=env, timeout=10)
        assert result.returncode == 0, result.stderr
        assert not result.stderr
        assert not (root / "out").exists() and not (tmp_path / "out").exists()
        return result.stdout
    return run


def test_quick_help_is_short_and_works_without_setup(fresh_checkout):
    quick = fresh_checkout("--help")
    assert fresh_checkout("-h") == fresh_checkout() == quick
    assert len(quick.splitlines()) <= 30
    assert "Audio-Star" in quick and "resume" in quick
    assert '--preview 150' in quick and '"book.epub"' in quick
    assert "--help-all" in quick and "--qwen-decoder" not in quick
    assert fresh_checkout("--profile", "missing", "--help") == quick


def test_full_help_and_tool_guides_do_not_require_a_profile(fresh_checkout):
    full = fresh_checkout("--help-all")
    for option in ("--profile", "--doctor", "--validate", "--json", "--repeat", "--adapter-rate",
                   "--qwen-decoder", "--no-fast", "--no-offline", "--accept-chapter", "--audit-device",
                   "--readalong-epub", "--import-report", "--cache-status"):
        assert option in full
    assert "--json" in fresh_checkout("--doctor", "-h")
    assert "--repeat" in fresh_checkout("--profile", "missing", "--validate", "--help")


def test_help_after_end_of_options_is_a_filename():
    # The help handler should leave a literal filename to the normal CLI.
    sys.path.insert(0, str(ROOT))
    from cli_options import print_help, render_parser
    assert not print_help(["--", "--help"])
    assert render_parser().parse_args(["--", "--help"]).input == "--help"
