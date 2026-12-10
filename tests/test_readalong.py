import sys
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).parent.parent))
from export_readalong import chapter_documents


def test_media_overlay_retains_intentional_silence_and_original_text():
    chapter = {"id": "c0001", "title": "Chapter 1", "file_start_ms": 10000, "file_end_ms": 12200}
    segments = [
        {"id": "s1", "text": "Chapter 1.\n\nA Genevese arrived.", "spoken_text": "Chapter 1.\n\nA Jen-uh-veez arrived.",
         "file_start_ms": 10000, "file_end_ms": 10900},
        {"id": "s2", "text": "He stopped & smiled.", "file_start_ms": 11200, "file_end_ms": 11900},
    ]
    xhtml, smil = chapter_documents(chapter, segments, "en")
    assert "Genevese" in xhtml and "Jen-uh-veez" not in xhtml
    assert "&amp;" in xhtml
    root = ET.fromstring(smil)
    clips = root.findall(".//{http://www.w3.org/ns/SMIL}audio")
    assert [(clip.get("clipBegin"), clip.get("clipEnd")) for clip in clips] == [
        ("00:00:10.000", "00:00:11.200"), ("00:00:11.200", "00:00:12.200")]
