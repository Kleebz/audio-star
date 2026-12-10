"""Model-free audiobook regression tests, including interrupted renders."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent))
from narration import (Chunk, apply_pronunciations, cache_key, clean_audio, prepare_chunks,
                       render_chapter, sentences, valid_wav, preview_excerpt, chapter_audit_entries, narration_chunks)
from audiobook import build_chapter_metadata, read_txt


def test_sentences_keep_dialogue_and_abbreviations():
    assert sentences('Dr. Smith said, “Wait!” Then he left.') == [
        'Dr. Smith said, “Wait!”', 'Then he left.']


def test_chunks_preserve_content_and_paragraphs():
    chunks = prepare_chunks("First sentence. Second sentence, with a clause.\n\nNew paragraph.",
                            32, .6, .2)
    assert all(len(chunk.text) <= 32 for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == "First sentence. Second sentence, with a clause. New paragraph."
    assert [chunk.pause for chunk in chunks] == [.2, .6, .6]


def test_long_word_is_not_discarded():
    word = "x" * 99
    chunks = prepare_chunks(word, 32)
    assert "".join(chunk.text for chunk in chunks) == word


def test_pronunciation_rules_are_literal_and_do_not_cascade():
    assert apply_pronunciations("Genevese Geneveses Dr. Jane Pierre",
                               {"Genevese": "Jen e veez", "Dr. Jane": "Doctor Jane",
                                "Pierre": "Genevese"}) == "Jen e veez Geneveses Doctor Jane Genevese"


def test_source_words_remain_attached_to_pronunciation_override():
    chunks = narration_chunks("A Genevese arrived.", {"Genevese": "Jen-uh-veez"}, 100, .45, .15)
    assert chunks == [Chunk("A Jen-uh-veez arrived.", .45, "A Genevese arrived.")]


def test_boundary_silence_trim_preserves_internal_silence():
    rate = 24000
    speech = np.full(rate // 4, .4, dtype=np.float32)
    silence = np.zeros(rate, dtype=np.float32)
    audio = clean_audio(np.concatenate([silence, speech, silence, speech, silence]), rate)
    assert 1.5 * rate <= len(audio) < 1.7 * rate
    assert np.count_nonzero(audio) < rate
    assert abs(audio[0]) < .001
    assert abs(audio[-1]) < .001


@pytest.mark.parametrize("audio", [[], [float("nan")], [0, 0, 0]])
def test_bad_audio_rejected(audio):
    with pytest.raises(ValueError):
        clean_audio(np.array(audio), 24000)


class FakeEngine:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def synthesize(self, text):
        self.calls.append(text)
        if text == self.fail:
            raise RuntimeError("simulated interruption")
        return np.full(2400, .4, dtype=np.float32)


def test_segment_resume_and_atomic_chapter(tmp_path):
    target = tmp_path / "chapter.wav"
    cache = tmp_path / "segments"
    chunks = [Chunk("one", .1), Chunk("two", .2), Chunk("three", .3)]
    first = FakeEngine("two")
    with pytest.raises(RuntimeError):
        render_chapter(first, chunks, target, cache, 24000)
    assert not target.exists()
    assert len(list(cache.glob("*.wav"))) == 1
    second = FakeEngine()
    duration = render_chapter(second, chunks, target, cache, 24000)
    assert second.calls == ["two", "three"]
    assert duration == pytest.approx(.9)
    assert sf.info(target).duration == pytest.approx(.9)
    assert valid_wav(target, 24000)
    assert render_chapter(None, chunks, target, cache, 24000) == pytest.approx(.9)


def test_audit_entries_track_exact_cached_segment_timestamps(tmp_path):
    target = tmp_path / "chapter.wav"
    cache = tmp_path / "segments"
    chunks = [Chunk("one", .1), Chunk("two", .2), Chunk("three", .3)]
    render_chapter(FakeEngine(), chunks, target, cache, 24000)
    audit = chapter_audit_entries(chunks, target, cache, 24000, "Chapter 1")
    assert [entry["expected"] for entry in audit] == ["one", "two", "three"]
    assert [entry["start_seconds"] for entry in audit] == pytest.approx([0, .2, .5])
    assert all(Path(entry["audio"]).is_file() for entry in audit)
    Path(audit[0]["audio"]).unlink()
    fallback = chapter_audit_entries(chunks, target, cache, 24000, "Chapter 1")
    assert fallback[0]["segment"] is None
    assert fallback[0]["expected"] == "one\n\ntwo\n\nthree"


def test_truncated_cache_rejected(tmp_path):
    target = tmp_path / "bad.wav"
    sf.write(target, np.zeros(2400), 24000, subtype="PCM_16")
    target.write_bytes(target.read_bytes()[:-1200])
    assert not valid_wav(target, 24000)


def test_settings_key_invalidates_changes():
    assert cache_key({"speed": 1, "voice": "a"}) != cache_key({"speed": 1, "voice": "b"})
    assert cache_key({"speed": 1, "voice": "a"}) == cache_key({"voice": "a", "speed": 1})


def test_headings_detected_before_unwrapping(tmp_path):
    path = tmp_path / "book.txt"
    path.write_text("Chapter 1\nFirst body.\nChapter 2\nSecond body.")
    chapters = read_txt(path)
    assert len(chapters) == 2
    assert chapters[0][1] == "Chapter 1.\n\nFirst body."
    assert chapters[1][1] == "Chapter 2.\n\nSecond body."


def test_gutenberg_markers_removed(tmp_path):
    path = tmp_path / "book.txt"
    path.write_text("license\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
                    "Actual book.\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nlicense")
    assert read_txt(path) == [("book", "Actual book.")]


def test_chapter_metadata_rounds_cumulative_duration():
    metadata = build_chapter_metadata(["A", "B", "C"], [.0016, .0016, .0016])
    assert "START=3\nEND=5" in metadata


def test_preview_ends_at_sentence_boundary_with_paragraphs_intact():
    text = "Chapter 1.\n\nI arrived at the old house. It was silent and dark. Then someone knocked."
    assert preview_excerpt(text, 15) == "Chapter 1.\n\nI arrived at the old house. It was silent and dark."


def test_preview_can_complete_short_sentence_after_limit():
    assert preview_excerpt("A long sentence continues after the cutoff. Then it ends.", 5) == "A long sentence continues after the cutoff."


def test_preview_preserves_short_text_and_handles_no_punctuation():
    text = "One two three four five six seven eight nine ten eleven twelve"
    assert preview_excerpt(text, 5) == "One two three four five"
    assert preview_excerpt(text, 20) == text


def test_continuous_context_keeps_paragraph_markers():
    chunks = prepare_chunks("Chapter 1.\n\nA short paragraph.\n\nA long paragraph continues here.", 45,
                            continuous_context=True)
    assert chunks[0].text == "Chapter 1.\n\nA short paragraph."
    assert chunks[1].text == "A long paragraph continues here."
    assert all(len(c.text) <= 45 for c in chunks)
    assert chunks[0].pause == .45
