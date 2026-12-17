"""Account for source text before chapter splitting, previews or pronunciation rules."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

from bs4 import NavigableString


def compact(text):
    return "".join(text.split())


@dataclass
class ImportReport:
    expected: list[str] = field(default_factory=list)
    exclusions: list[dict] = field(default_factory=list)
    changes: Counter = field(default_factory=Counter)
    warnings: list[str] = field(default_factory=list)
    changed: bool = False  # new extraction policy affects this book's cache key
    # Keyed by the original chapter identifier, even during one-chapter previews.
    titles: dict[str, str] = field(default_factory=dict)

    def exclude(self, document, reason, text):
        self.exclusions.append({"document": document, "reason": reason, "text": text.strip()})

    def verify(self, chapters):
        expected = compact("".join(self.expected))
        actual = compact("".join(body for _, body in chapters))
        if expected != actual:
            offset = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
                          min(len(expected), len(actual)))
            raise ValueError(f"Import integrity check failed at character {offset + 1}. "
                             f"Expected {expected[offset:offset+45]!r}, found {actual[offset:offset+45]!r}. "
                             "Check the source before synthesis.")
        return len(expected)

    def as_dict(self, path: Path, chapters):
        verified = self.verify(chapters)
        return {"source": path.name, "chapters": len(chapters),
                "chapter_titles": [self.titles[name] for name, _ in chapters],
                "verified_nonspace_characters": verified,
                "excluded_blocks": dict(Counter(x["reason"] for x in self.exclusions)),
                "changes": dict(self.changes), "warnings": self.warnings, "exclusions": self.exclusions}

    def describe(self, data):
        counts = ", ".join(f"{k} ({n})" for k, n in data["excluded_blocks"].items())
        print(f"Source text verified in order • {data['verified_nonspace_characters']:,} non-space characters")
        print(f"  Excluded: {counts or 'none'}. Use --import-report to review.")
        for warning in self.warnings:
            print(f"  Warning: {warning}")

    @staticmethod
    def save(path, data):
        if path.parent.is_symlink():
            raise ValueError("Use a reports directory inside the output root")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


# Restrict spacing repairs to complete, unambiguous chapter headings.
JOINED = re.compile(r"(?im)^([ \t]*chapter)([0-9]+|[ivxlcdm]+)([.\t ]*)$")


def space_headings(text, report):
    result, count = JOINED.subn(r"\1 \2\3", text)
    if count:
        report.changes["chapter spacing"] += count
        report.changed = True
    return result


def heading_title(tag, fallback, report):
    """A caption can be inside an h2 and duplicated in the EPUB TOC label."""
    if tag.name in ("h1", "h2", "h3") and tag.select_one(".caption, figcaption"):
        label = tag.get_text(" ", strip=True)
        match = re.search(r"\bchapter\s*([0-9]+|[ivxlcdm]+)\.?$", label, re.I)
        if match:
            report.changed = True
            return "Chapter " + match[1]
    return space_headings(fallback, report)


def _local_links(tag):
    links = tag.select("a[href]")
    return bool(links) and all(not urlsplit(a["href"]).scheme and not urlsplit(a["href"]).netloc
                               for a in links)


def _links_only(tag):
    return (_local_links(tag) and
            all(s.find_parent("a", href=True) or not s.strip() for s in tag.strings))


def _navigation_only(tag):
    # Mixed TOC documents sometimes include a preface or endnotes. Keep any
    # prose outside the navigation list, even in a nominal navigation element.
    if not _local_links(tag):
        return False
    # EPUB generators often use the book's title as the navigation label.
    label = tag.find(["h1", "h2", "h3"], recursive=False)
    if label and tag.name != "nav" and label.get_text(" ", strip=True).casefold() not in (
            "contents", "table of contents", "landmarks", "pages", "page list"):
        label = None
    return all(not s.strip() or s.find_parent("a", href=True) or
               (label is not None and s.find_parent(["h1", "h2", "h3"]) is label)
               for s in tag.strings)


def _illustration_index(heading, table):
    # Only a labeled index with page links in every entry. Retain real figure
    # captions even if their text also occurs in this list.
    if not (heading.select_one('[id="LIST_OF_ILLUSTRATIONS"]') or
            heading.get_text(" ", strip=True).casefold().rstrip(".") == "list of illustrations"):
        return False
    rows = table.find_all("tr")
    if rows and rows[0].get_text(strip=True).casefold() == "page":
        rows = rows[1:]
    if len(rows) < 2 or not _local_links(table) or table.select_one("caption, aside, figcaption"):
        return False
    for row in rows:
        cells = row.find_all(["td", "th"])
        if len(cells) != 2 or not cells[1].select_one('a[href*="#page_"]'):
            return False
        if not re.fullmatch(r"[0-9]+|[ivxlcdm]+", cells[1].get_text(strip=True), re.I):
            return False
    return True


def clean_markup(body, document, report, *, guide_type=None):
    """Snapshot visible text nodes, then account for every explicitly removed node."""
    for tag in body(["script", "style"]):
        tag.decompose()
    illustrated = False
    for image in body.select(".letra img[alt], .dropcap img[alt], img.dropcap[alt]"):
        letter = image["alt"].strip()
        if re.fullmatch(r"""[“‘"']?[^\W\d_]""", letter):
            image.replace_with(NavigableString(letter))
            report.changes["restored initial"] += 1
            illustrated = True

    # Keep references to the original strings so extraction bugs after this
    # point (including dropped sections and reordering) fail the final check.
    original = [(id(s), str(s)) for s in body.strings]
    removed = set()

    def remove(tag, reason, *, new=False):
        if tag.parent is None and tag is not body:
            return
        removed.update(id(s) for s in tag.strings)
        report.exclude(document, reason, tag.get_text(" ", strip=True))
        if new:
            report.changed = True
        if tag is body:
            tag.clear()
        else:
            tag.decompose()

    for tag in body.select(".pg-boilerplate, #pg-header, #pg-footer"):
        remove(tag, "Gutenberg boilerplate")
    for tag in body.select("nav, [role='doc-toc'], [epub\\:type~='toc'], .toc"):
        if tag.parent is None:
            continue
        if _navigation_only(tag):
            remove(tag, "navigation", new=tag.name != "nav")
        elif tag.name == "nav" and tag.get_text(strip=True):
            for group in tag.select("ol, ul"):
                if group.parent and _links_only(group):
                    remove(group, "navigation")
            if tag.get_text(strip=True):
                report.changed = True
                report.warnings.append(f"Kept text mixed with navigation in {document}.")
    for tag in body.select(".pagenum, [role='doc-pagebreak'], [epub\\:type~='pagebreak']"):
        if tag.parent is None:
            continue
        label = tag.get_text(" ", strip=True).strip(" []{}().-")
        if not label or re.fullmatch(r"(?:page\s*)?(?:[0-9]+|[ivxlcdm]+)", label, re.I):
            remove(tag, "page marker", new=tag.has_attr("epub:type"))
        else:
            report.changed = True
            report.warnings.append(f"Kept text inside an ambiguous page marker in {document}.")
    if (body.select_one("img.x-ebookmaker-wrapper") and body.select_one('a[title="back"]')
            and body.get_text(strip=True) == "back"):
        remove(body, "image return link")
        illustrated = True
    for tag in body.select('span[id^="img_"], p, figcaption, .caption'):
        if tag.parent and tag.get_text(strip=True).casefold() in ("[illustration]", "[image]"):
            remove(tag, "image placeholder", new=not (tag.name == "span" and tag.get("id", "").startswith("img_")))
    for table in body.select("table"):
        if not table.parent:
            continue
        heading = table.find_previous_sibling()
        if not heading or heading.name not in ("h1", "h2", "h3"):
            continue
        if (heading.get_text(" ", strip=True).casefold().rstrip(".") in ("contents", "table of contents")
                and _links_only(table)):
            remove(heading, "navigation", new=True)
            remove(table, "navigation", new=True)
        elif _illustration_index(heading, table):
            remove(heading, "illustration index", new=True)
            remove(table, "illustration index", new=True)
    if guide_type == "toc" and _navigation_only(body):
        remove(body, "navigation")
    if (guide_type == "cover" or Path(document).stem.lower() in ("cover", "coverpage")) and (
            body.get_text(strip=True).casefold() == "cover"):
        remove(body, "cover label")
    if guide_type and body.get_text(strip=True):
        report.changed = True  # formerly skipped the entire document
    report.expected.append("".join(text for key, text in original if key not in removed))
    return illustrated
