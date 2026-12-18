"""A fresh checkout must explain how to start before it loads optional packages."""
import json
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
    for name in ("audiobook.py", "cli_options.py", "profile_cli.py", "render_book.sh"):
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
    assert "--batch DIRECTORY" in quick
    assert "Audio-Star" in quick and "resume" in quick
    assert '--preview 150' in quick and '"book.epub"' in quick
    assert "--list-profiles" in quick and "--help-all" in quick and "--qwen-decoder" not in quick
    assert fresh_checkout("--profile", "missing", "--help") == quick


def test_full_help_and_tool_guides_do_not_require_a_profile(fresh_checkout):
    full = fresh_checkout("--help-all")
    for option in ("--profile", "--list-profiles", "--doctor", "--validate", "--json", "--repeat", "--adapter-rate",
                   "--qwen-decoder", "--no-fast", "--no-offline", "--accept-chapter", "--audit-device",
                   "--readalong-epub", "--import-report", "--cache-status",
                   "--batch", "--continue-on-error", "--fail-fast", "--cooldown", "--library-layout"):
        assert option in full
    assert "--json" in fresh_checkout("--doctor", "-h")
    assert "--json" in fresh_checkout("--list-profiles", "-h")
    assert "--repeat" in fresh_checkout("--profile", "missing", "--validate", "--help")


def test_list_profiles_without_setup(fresh_checkout, tmp_path):
    profiles = tmp_path / "checkout with spaces" / "profiles"
    assert json.loads(fresh_checkout("--list-profiles", "--json")) == {"profiles": []}
    profiles.mkdir()
    shutil.copy(ROOT / "profiles/gtx-1080-ti.toml", profiles)
    assert "Faster-Qwen" in fresh_checkout("--list-profiles")
    private = profiles / "private"
    private.mkdir()
    (private / "reader.toml").write_text(
        'engine = "qwen"\n[options]\nqwen_reference = "voices/private/secret.wav"\n'
        'qwen_reference_text = "secret.txt"')
    (private / "broken.toml").write_text('secret = "incomplete')
    (profiles / "local-old.toml").write_text('engine = "kokoro"')
    table = fresh_checkout("--list-profiles")
    assert [line.split() for line in table.splitlines()] == [
        ["PROFILE", "ENGINE", "TYPE"],
        ["gtx-1080-ti", "Faster-Qwen", "Built-in"],
        ["local-old", "Kokoro", "Private"],
        ["broken", "Invalid", "Private"],
        ["reader", "Qwen", "Private"],
    ]
    output = fresh_checkout("--json", "--list-profiles")
    assert "secret" not in output + table and str(tmp_path) not in output + table
    rows = json.loads(output)["profiles"]
    assert rows[0] == {"name": "gtx-1080-ti", "selector": "gtx-1080-ti",
                       "engine": "qwen", "fast": True, "type": "built-in"}
    assert rows[2]["engine"] is None and rows[3]["selector"] == "reader"

    (private / "gtx-1080-ti.toml").write_text('engine = "adapter"')
    rows = json.loads(fresh_checkout("--list-profiles", "--json"))["profiles"]
    assert [r["selector"] for r in rows if r["name"] == "gtx-1080-ti"] == [
        "profiles/gtx-1080-ti.toml", "profiles/private/gtx-1080-ti.toml"]


def test_help_after_end_of_options_is_a_filename():
    # The help handler should leave a literal filename to the normal CLI.
    sys.path.insert(0, str(ROOT))
    from cli_options import print_help, render_parser
    assert not print_help(["--", "--help"])
    assert render_parser().parse_args(["--", "--help"]).input == "--help"
