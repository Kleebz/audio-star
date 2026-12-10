from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from audit_audio import compare_text, audit


def test_audit_ignores_punctuation_and_spelling_variants():
    result = compare_text("Chapter 1. The counsellors spoke with honour.",
                          "Chapter one, the counselors spoke with honor!")
    assert result["status"] == "pass"


def test_audit_detects_repeated_phrase():
    result = compare_text("She opened the front door and walked toward the station.",
                          "She opened the front door and walked toward the station. Opened the front door.")
    assert result["status"] == "review"
    assert result["differences"] == [{"type": "insert", "expected": "", "heard": "opened the front door", "count": 4}]


def test_audit_detects_missing_phrase_and_empty_audio():
    result = compare_text("She opened the front door and walked toward the station.",
                          "She opened the station.")
    assert result["status"] == "review"
    assert compare_text("Chapter one", "")["status"] == "review"


def test_one_rare_word_substitution_is_minor_not_proof_of_pronunciation_error():
    result = compare_text("I am by birth a Genevese, and my family is one of the most distinguished.",
                          "I am by birth a Genovese, and my family is one of the most distinguished.")
    assert result["status"] == "minor"


def test_audit_report_retains_chapter_time_without_temporary_paths(tmp_path):
    src = tmp_path / "seg.wav"
    entries = [{"chapter": "Letter 1", "segment": 2, "start_seconds": 12.5,
                "duration_seconds": 8.0, "audio": str(src), "expected": "She smiled."}]
    report = audit(entries, lambda path: "She smiled.")
    assert report["summary"] == {"pass": 1, "minor": 0, "review": 0}
    assert report["segments"][0]["start_seconds"] == 12.5
    assert "audio" not in report["segments"][0]


def test_audit_reuses_transcript_for_exact_audio_only(tmp_path):
    src = tmp_path / "seg.wav"
    src.write_bytes(b"example audio")
    entries = [{"chapter": "A", "audio": str(src), "expected": "She smiled."}]
    calls = []
    def transcribe(path):
        calls.append(path)
        return "She smiled."
    cache = tmp_path / "checkpoints"
    for _ in range(2):
        assert audit(entries, transcribe, cache=cache, model_key="model-a")["summary"]["pass"] == 1
    assert len(calls) == 1
    audit(entries, transcribe, cache=cache, model_key="model-b")
    assert len(calls) == 2
    src.write_bytes(b"different audio")
    audit(entries, transcribe, cache=cache, model_key="model-a")
    assert len(calls) == 3
