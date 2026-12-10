import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from sync_text import export_sync, timestamp


def test_sync_index_uses_source_not_pronunciation_spellings(tmp_path):
    audio = tmp_path / "test.m4b"
    audio.write_bytes(b"audio bytes")
    index = tmp_path / "test.m4b.sync.json"
    body = "A Genevese & his friend.\n\n<End>"
    entries = [[{"start_seconds": 0.0, "duration_seconds": 2.25, "segment": 1,
                 "source_text": body, "expected": "A Jen-uh-veez & his friend.\n\n<End>"}]]
    export_sync(index, [audio], ["Chapter 1"], [body], [2.7], entries,
                split=False, fmt="m4b", title="A Book", author=None,
                source={"filename": "test.txt", "sha256": "source-hash"})
    manifest = json.loads(index.read_text())
    assert manifest["schema"] == "audio-star.sync"
    assert manifest["version"] == 1
    assert manifest["duration_ms"] == 2700
    assert manifest["audio"][0]["sha256"] == hashlib.sha256(audio.read_bytes()).hexdigest()
    segment = manifest["segments"][0]
    assert segment["text"] == body
    assert "Jen-uh-veez" in segment["spoken_text"]
    assert segment["end_ms"] == 2250
    vtt = (tmp_path / "test.m4b.vtt").read_text()
    assert "00:00:00.000 --> 00:00:02.250" in vtt
    assert "A Genevese &amp; his friend.\n&lt;End&gt;" in vtt
    assert "Jen-uh-veez" not in vtt


def test_webvtt_large_book_timestamp():
    assert timestamp(360_000_123) == "100:00:00.123"
