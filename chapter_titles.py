"""Player labels only. Leave source text, checkpoint keys and track paths alone."""
from __future__ import annotations

import re

_ROMAN = re.compile(r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
_VALUES = dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)
_NUMBERED = re.compile(
    r"(?:(chapter|part|book|volume|letter)\s+)?([0-9]{1,4}|[IVXLCDM]+)"
    r"(?:(?:[.:)\-–—]+\s*|\s+[\-–—:]?\s*)(.*))?", re.I)
_SECTION = re.compile(r"title page|preface|foreword|introduction|prologue|epilogue|afterword|"
                      r"acknowledge?ments|dedication|contents|table of contents|appendix|index", re.I)


def _numbered(text):
    match = _NUMBERED.fullmatch(text)
    if not match:
        return None
    kind, numeral, subtitle = match.groups()
    # Bare numbers with prose, dates and decimal section numbers are ambiguous.
    if not kind and subtitle and not re.match(r"^[\dIVXLCDM]+(?:[.):]\s+|\s*[–—-]\s*)", text):
        return None
    if not kind and (numeral != numeral.upper() or (len(numeral) == 4 and numeral.isdigit())):
        return None
    if numeral.isdigit():
        number = int(numeral)
    else:
        roman = numeral.upper()
        if not _ROMAN.fullmatch(roman):
            return None
        number = previous = 0
        for char in reversed(roman):
            value = _VALUES[char]
            number += -value if value < previous else value
            previous = value
    return f"{(kind or 'Chapter').capitalize()} {number}", subtitle or ""


def _clean(text):
    return " ".join((text or "").split())


def section_heading(text):
    """Only recognize explicit front/back matter on a standalone line."""
    first = text.strip().partition("\n")[0].strip().rstrip(".:")
    return first.capitalize() if _SECTION.fullmatch(first) else ""


def _words(text):
    return re.findall(r"\w+", text.casefold())


def display_title(heading, toc="", *, body="", fallback=""):
    """Prefer a real heading, supplement a number with its linked TOC title."""
    heading, toc = _clean(heading), _clean(toc)
    if toc.casefold().rstrip(".") == "title page":
        return "Title page"
    if re.fullmatch(r"(?:section|page) \d+|.*\.x?html?", toc, re.I):
        toc = ""
    if re.fullmatch(r"(?:section|page) \d+", heading, re.I) and toc:
        heading = ""
    title = heading or toc or section_heading(body) or fallback
    if _SECTION.fullmatch(title.rstrip(".")):
        return title.rstrip(".").capitalize()
    numbered = _numbered(title)
    if numbered:
        prefix, subtitle = numbered
        if not subtitle and heading and toc:
            other = _numbered(toc)
            if other and other[0] == prefix:
                subtitle = other[1]
            elif not other and not re.search(r"\bchapter(?:\b|\d)", toc, re.I):
                subtitle = toc
        return f"{prefix} — {subtitle}" if subtitle else prefix
    # Some publishers put the number in a paragraph and wrap long titles
    # across blocks. Match the whole name or a substantial first line.
    if not heading and toc:
        target = _words(toc)
        for block in body[:1024].split("\n\n", 4)[:4]:
            candidate = _numbered(_clean(block))
            if not candidate:
                continue
            printed = _words(candidate[1])
            if printed and (printed == target or (len(printed) >= 4 and printed == target[:len(printed)])):
                return f"{candidate[0]} — {toc}"
    return title


def matches_heading(paragraph, title):
    """Avoid inserting a second heading into the synchronized reading text."""
    paragraph = _clean(paragraph)
    label = display_title(paragraph).casefold().rstrip(".?!")
    title = title.casefold().rstrip(".?!")
    return label == title or (bool(_numbered(paragraph)) and title.startswith(label + " — "))
