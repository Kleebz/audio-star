"""Verify coverage against source text before loading any speech models."""
import json
from pathlib import Path
import sys

import pytest
from ebooklib import epub

sys.path.insert(0, str(Path(__file__).parent.parent))
import audiobook
from import_check import ImportReport, compact


def book_with(*documents):
    book = epub.EpubBook()
    book.set_identifier("test")
    book.set_title("Import test")
    book.set_language("en")
    book.spine = []
    for number, (name, html) in enumerate(documents):
        chapter = epub.EpubHtml(uid=f"item{number}", file_name=name, title=name)
        chapter.content = f"<html><body>{html}</body></html>"
        book.add_item(chapter)
        book.spine.append((chapter.id, "yes"))
    return book


def extract(book):
    report = ImportReport()
    chapters, version = audiobook.extract_epub(book, report=report)
    report.verify(chapters)
    return chapters, report, version


def test_preserve_short_text_and_repair_only_joined_chapter_heading(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text("For Mom.\n\nPart I\nCHAPTERXXVII.\n\nKeep CHAPTERXXVII in prose.\nChapter 28")
    report = ImportReport()
    chapters = audiobook.read_txt(source, report=report)
    report.verify(chapters)
    assert [body for _, body in chapters] == [
        "For Mom.", "Part I.", "CHAPTER XXVII.\n\nKeep CHAPTERXXVII in prose.", "Chapter 28."]
    assert report.changed and not report.exclusions


def test_preserve_short_epub_sections_and_ambiguous_filenames():
    chapters, report, version = extract(book_with(
        ("contents.xhtml", "<h2>Under Cover</h2><p>We ran.</p>"),
        ("copyright.xhtml", "<h2>Copyright Law</h2><p>Short but important.</p>"),
        ("cover.xhtml", "<p>For my family.</p>"),
        ("toc.xhtml", "<p>The contents of the box.</p>")))
    assert [text for _, text in chapters] == ["Under Cover\n\nWe ran.",
        "Copyright Law\n\nShort but important.", "For my family.", "The contents of the box."]
    assert not report.exclusions and version == "source-preserving-v5"


def test_text_markers_need_an_explicit_pair(tmp_path):
    path = tmp_path / "book.txt"
    header = "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***"
    path.write_text(f"A true preface.\n{header}\nFirst story.")
    report = ImportReport()
    chapters = audiobook.read_txt(path, report=report)
    report.verify(chapters)
    assert chapters[0][1].startswith("A true preface.") and report.warnings
    path.write_text(f"License.\n{header}\nReal preface.\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nTail.")
    report = ImportReport()
    chapters = audiobook.read_txt(path, report=report)
    report.verify(chapters)
    assert chapters == [("book", "Real preface.")]
    assert len(report.exclusions) == 2
    assert "License." in report.exclusions[0]["text"] and "Tail." in report.exclusions[1]["text"]


def test_keep_prose_captions_and_notes_only_exclude_navigation_and_page_numbers():
    book = book_with(("story.xhtml", """
        <p class="toc"><a href="#a">Chapter 1</a><a href="#b">Chapter 2</a></p>
        <p class="toc">About <a href="#a">this story</a> and its author.</p>
        <h2 id="a"><img src="unused.png"/><span class="caption">The ducks.</span><br/>CHAPTERXXVII.</h2>
        <p>Read <span role="doc-pagebreak">[24]</span> on.</p>
        <p class="pagenum">More than just a number.</p>
        <figure><img alt="A duck" src="data:image/png;base64,ABCDEFG"/>
        <figcaption>Duck population decreased by half.</figcaption></figure>
        <p>[Illustration]</p><p>[Image] is a token.</p>
        <aside role="doc-footnote">The source was a census.</aside>"""))
    chapters, report, _ = extract(book)
    title, text = chapters[0]
    assert title == "01_Chapter_XXVII"
    assert "The ducks.\n\nCHAPTER XXVII." in text
    assert "About this story and its author." in text and "More than just a number." in text
    assert "Duck population decreased by half." in text and "The source was a census." in text
    assert "[Image] is a token." in text
    assert all(s not in text for s in ["ABCDEFG", "unused.png", "Chapter 1", "[24]", "[Illustration]"])
    assert {r["reason"] for r in report.exclusions} == {"navigation", "page marker", "image placeholder"}


def test_only_remove_verified_link_tables():
    book = book_with(("intro.xhtml", """
        <h2>Contents</h2><table><tr><td><a href="ch.xhtml">A story</a></td></tr></table>
        <h2>List of Illustrations</h2><table><tr><td>Map</td><td><a href="#page_5">5</a></td></tr>
        <tr><td>Chart</td><td><a href="#page_8">8</a></td></tr></table>
        <h2>Contents</h2><table><tr><td>Water</td><td>82%</td></tr></table>
        <h2>List of Illustrations</h2><table><tr><td>Original research</td></tr></table>
        <h2>Preface</h2><p>Do not omit me.</p>"""))
    chapters, report, _ = extract(book)
    text = chapters[0][1]
    assert "A story" not in text and "Map" not in text
    assert "Water" in text and "82%" in text and "Original research" in text
    assert "Do not omit me." in text
    assert [r["reason"] for r in report.exclusions] == ["navigation"] * 2 + ["illustration index"] * 2


def test_spine_guide_and_supplementary_text():
    book = book_with(("guide.xhtml", '<nav><a href="story.xhtml">Jump to story</a></nav><p>Preface.</p>'),
                     ("story.xhtml", "<p>Story.</p>"), ("notes.xhtml", "<aside>My notes.</aside>"),
                     ("other.xhtml", "<p>Detached material.</p>"))
    book.guide = [{"type": "toc", "href": "guide.xhtml"}]
    book.spine.pop()
    book.spine[-1] = ("item2", "no")
    chapters, report, _ = extract(book)
    assert [c[1] for c in chapters] == ["Preface.", "Story.", "My notes."]
    assert any(x["text"] == "Detached material." for x in report.exclusions)
    assert len(report.warnings) == 2


@pytest.mark.parametrize("bad", ["First", "SecondFirst", "FirstSecondSecond", "First changed Second"])
def test_detect_truncation_reordering_duplication_and_changes(bad):
    report = ImportReport(expected=["First", "Second"])
    report.verify([("one", "First\n\nSecond")])
    with pytest.raises(ValueError, match="integrity check failed"):
        report.verify([("one", bad)])


def test_import_report_cli_does_not_render_or_modify_inputs(tmp_path, monkeypatch, capsys):
    source = tmp_path / "book.epub"
    book = book_with(("ch.xhtml", '<h1>First</h1><p>Hello <span class="pagenum">12</span> world.</p>'))
    book.spine = [book.get_item_with_id("item0")]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(source), book)
    before = source.read_bytes()
    monkeypatch.setattr(sys, "argv", ["audiobook.py", str(source), "--library", "--import-report",
                                     "--out", str(tmp_path / "out")])
    monkeypatch.setattr(audiobook, "load_engine", lambda *a: pytest.fail("speech model loaded"))
    assert audiobook.main() == 0
    data = json.loads(capsys.readouterr().out)
    assert data["exclusions"] == [{"document": "ch.xhtml", "reason": "page marker", "text": "12"}]
    assert data["verified_nonspace_characters"] == len(compact("First Hello world."))
    assert source.read_bytes() == before and not (tmp_path / "out").exists()


@pytest.mark.parametrize("options", [[], ["--preflight"], ["--chapter", "1"], ["--preview", "10"]])
def test_stop_on_unexplained_omissions_before_any_synthesis(tmp_path, monkeypatch, capsys, options):
    source = tmp_path / "book.txt"
    source.write_text("Chapter 1\nKeep me.\nChapter 2\nAnd me.")
    reader = audiobook.read_txt
    monkeypatch.setattr(audiobook, "read_txt", lambda *a, **kw: reader(*a, **kw)[:1])
    monkeypatch.setattr(sys, "argv", ["audiobook.py", str(source), *options])
    with pytest.raises(SystemExit):
        audiobook.main()
    assert "Import integrity check failed" in capsys.readouterr().err


def test_mixed_navigation_and_table_cells_preserve_adjacent_words():
    book = book_with(("text.xhtml", """
        <nav><ul><li><a href="#notes">Notes</a></li></ul><p>Actual introduction.</p></nav>
        <table><tr><td>Red</td><td>Blue</td></tr></table>
        <p id="notes">Final notes.</p>"""))
    chapters, report, version = extract(book)
    assert chapters[0][1] == "Actual introduction.\n\nRed Blue\n\nFinal notes."
    assert report.exclusions[0]["text"] == "Notes"
    assert version == "source-preserving-v5"


def test_block_separated_tables_remain_cache_compatible():
    book = book_with(("old.xhtml", "<table><tr><th>Original:</th><td><div>Notes.</div></td></tr></table>"))
    chapters, _, version = extract(book)
    assert chapters == [("01_Section_1", "Original:\n\nNotes.")]
    assert version == "gutenberg-clean-html-v3"


def test_txt_cache_identity_changes_only_when_output_changes(tmp_path):
    for name, intro, changed in (("short", "Title.", True), ("long", "Words. " * 10, False), ("none", "", False)):
        source = tmp_path / f"{name}.txt"
        source.write_text(intro + "\nChapter 1\nA day.")
        report = ImportReport()
        report.verify(audiobook.read_txt(source, report=report))
        assert report.changed == changed


def test_missing_spine_reference_is_not_silently_ignored():
    book = book_with(("text.xhtml", "<p>Text.</p>"))
    book.spine.append(("missing", "yes"))
    with pytest.raises(ValueError, match="Missing EPUB reading-order document"):
        extract(book)
