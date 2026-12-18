"""Audiobookshelf book folders and portable OPF metadata."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def component(value: str, fallback: str) -> str:
    """Keep readable names, including Unicode, within portable filename limits."""
    name = unicodedata.normalize("NFC", value)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    name = " ".join(name.split()).strip(" .")
    name = name.encode()[:180].decode(errors="ignore").rstrip(" .") or fallback
    if re.fullmatch(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", name, re.I):
        name = "_" + name
    return name


@dataclass(frozen=True)
class LibraryBook:
    title: str
    author: str | None
    series: str = ""
    number: str = ""
    language: str = ""
    date: str = ""
    publisher: str = ""
    description: str = ""
    subjects: tuple[str, ...] = ()
    isbn: str = ""

    @property
    def stem(self):
        return component(self.title, "Untitled")

    @property
    def folder(self):
        return Path("library") / self.stem

    @property
    def author_folder(self):
        path = Path("library") / component(self.author or "", "Unknown Author")
        if self.series:
            path /= component(self.series, "Series")
        prefix = f"{self.number} - " if self.number and self.series else ""
        return path / component(prefix + self.stem, "Untitled")

    def output_folder(self, root: Path, layout: str | None, index_name: str) -> Path:
        """Prefer title folders for new books and keep earlier exports in place."""
        if layout == "author":
            return self.author_folder
        # The title-only path may belong to a different author. Check the
        # specific path first. check_destination verifies the actual edition.
        if layout is None and (root / self.author_folder / index_name).is_file():
            return self.author_folder
        return self.folder

    def write_companions(self, stage: Path, source: Path, source_hash: str, cover: bytes | None):
        if source.suffix.lower() == ".epub":
            target = stage / f"{self.stem}.epub"
            shutil.copyfile(source, target)
            if digest(target) != source_hash:
                raise ValueError("Source EPUB changed during rendering")
        if cover:
            (stage / "cover.jpg").write_bytes(cover)
        package = ET.Element("package", {"xmlns": "http://www.idpf.org/2007/opf",
            "xmlns:dc": "http://purl.org/dc/elements/1.1/", "xmlns:opf": "http://www.idpf.org/2007/opf",
            "version": "2.0", "unique-identifier": "book-id"})
        meta = ET.SubElement(package, "metadata")
        ET.SubElement(meta, "dc:identifier", id="book-id").text = "urn:sha256:" + source_hash
        if self.isbn:
            ET.SubElement(meta, "dc:identifier", {"opf:scheme": "ISBN"}).text = self.isbn
        if self.author:
            ET.SubElement(meta, "dc:creator", {"opf:role": "aut"}).text = self.author
        for key in ("title", "language", "date", "publisher", "description"):
            if value := getattr(self, key):
                ET.SubElement(meta, "dc:" + key).text = value
        for subject in self.subjects:
            ET.SubElement(meta, "dc:subject").text = subject
        if self.series:
            ET.SubElement(meta, "meta", name="calibre:series", content=self.series)
            if self.number:
                ET.SubElement(meta, "meta", name="calibre:series_index", content=self.number)
        ET.indent(package)
        opf = stage / "metadata.opf"
        ET.ElementTree(package).write(opf, encoding="utf-8", xml_declaration=True)
        ET.parse(opf)


def read_metadata(book, title, author, series=None, number=None):
    """Support Calibre EPUB 2 and explicitly marked EPUB 3 series."""
    def values(key):
        return [v.strip() for v, _ in book.get_metadata("DC", key) if v and v.strip()] if book else []

    def first(key):
        return next(iter(values(key)), "")

    meta = book.get_metadata("OPF", "meta") if book else []
    named = {a["name"]: a.get("content", "") for _, a in meta if "name" in a}
    found = named.get("calibre:series", "")
    position = named.get("calibre:series_index", "")
    if not found:
        for text, attrs in meta:
            if attrs.get("property") != "belongs-to-collection" or not attrs.get("id"):
                continue
            refinements = {a.get("property"): v for v, a in meta
                           if a.get("refines") == "#" + attrs["id"]}
            if refinements.get("collection-type") == "series":
                found = text or ""
                position = refinements.get("group-position") or ""
                break
    if series is not None and series != found:
        position = ""
    if number is not None:
        position = number
    if not re.fullmatch(r"\d+(?:\.\d+)?", position):
        position = ""
    if position.endswith(".0"):
        position = position[:-2]
    identifiers = [re.sub(r"[-\s]", "", re.sub("^urn:isbn:", "", x, flags=re.I))
                   for x in values("identifier")]
    isbn = next((x for x in identifiers if re.fullmatch(r"(?:97[89]\d{10}|\d{9}[\dXx])", x)), "")
    return LibraryBook(title, author, found if series is None else series, position,
                       first("language"), first("date"), first("publisher"), first("description"),
                       tuple(values("subject")), isbn)


def check_destination(root: Path, folder: Path, index_name: str, source_hash: str,
                      audio_names: set[str], render_key: str | None = None, *, verified_legacy=None):
    """Only update a known edition with the same source and track layout."""
    target = root
    for depth, part in enumerate(folder.parts, 1):
        target /= part
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise ValueError(f"Unsafe library destination: {target}")
        if target.exists() and target.stat().st_dev != root.stat().st_dev:
            raise ValueError(f"Book and staging directory must share a filesystem. Change --out: {root}")
        if 1 < depth < len(folder.parts) and target.is_dir():
            if any(p.is_file() and (p.suffix.lower() in {".m4b", ".mp3", ".wav", ".epub"}
                                    or p.name == "metadata.opf") for p in target.iterdir()):
                raise ValueError(f"Cannot put another book inside {target}. Choose another --out.")
    if not target.exists() or not any(target.iterdir()):
        return
    try:
        previous = json.loads((target / index_name).read_text(encoding="utf-8"))
        key = previous["source"].get("render_key")
        matches = key == render_key or (key is None and verified_legacy is not None
                                        and digest(target / index_name) == verified_legacy)
        same = (render_key is not None and matches and
                previous["source"]["sha256"] == source_hash and
                {a["href"] for a in previous["audio"]} == audio_names)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        same = False
    if not same:
        raise ValueError(f"Existing book or different format at {target}. Use a separate --out directory.")
