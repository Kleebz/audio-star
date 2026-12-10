"""Extract EPUB library metadata and prepare an interoperable cover image."""
from __future__ import annotations

import posixpath
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit


def epub_cover(book) -> tuple[bytes, str] | None:
    from ebooklib import epub, ITEM_IMAGE

    # EPUB 3 cover-image property is exposed as EpubCover by ebooklib.
    items = list(book.get_items())
    for item in items:
        if isinstance(item, epub.EpubCover) or "cover-image" in (getattr(item, "properties", None) or []):
            if item.media_type.startswith("image/"):
                return item.get_content(), item.get_name()
    # EPUB 2 uses a named metadata element referring to the manifest image ID.
    # Ebooklib versions expose this through either the cover or meta key.
    for key in ("cover", "meta"):
        for _, attributes in book.get_metadata("OPF", key):
            if key == "cover" or attributes.get("name") == "cover":
                item = book.get_item_with_id(attributes.get("content", ""))
                if item is not None and item.media_type.startswith("image/"):
                    return item.get_content(), item.get_name()
    # A declared cover HTML page often contains the image instead.
    from bs4 import BeautifulSoup
    for reference in book.guide:
        if reference.get("type") != "cover":
            continue
        href = urlsplit(reference.get("href", ""))
        if href.scheme or href.netloc:
            continue
        page = book.get_item_with_href(unquote(href.path))
        if page is None:
            continue
        if page.media_type.startswith("image/"):
            return page.get_content(), page.get_name()
        soup = BeautifulSoup(page.get_content(), "html.parser")
        image = soup.find("img", src=True)
        if image is None:
            continue
        image_url = urlsplit(image["src"])
        if image_url.scheme or image_url.netloc:
            continue
        image_name = posixpath.normpath(posixpath.join(posixpath.dirname(page.get_name()), unquote(image_url.path)))
        candidate = book.get_item_with_href(image_name)
        if candidate is not None and candidate.media_type.startswith("image/"):
            return candidate.get_content(), candidate.get_name()
    # Explicitly cover-named images are a conservative fallback; never pick an
    # arbitrary first illustration from the book.
    for item in items:
        name = Path(item.get_name()).stem
        if (item.get_type() == ITEM_IMAGE or item.media_type.startswith("image/")) and re.search(r"(?:^|[_-])cover(?:[_-]image)?$", name, re.I):
            return item.get_content(), item.get_name()
    return None


def prepare_cover(source: Path, target: Path) -> Path:
    """Normalize an image to a bounded JPEG for MP4/ID3 cover attachments."""
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
                    "-vf", "scale='min(1600,iw)':'min(1600,ih)':force_original_aspect_ratio=decrease",
                    "-frames:v", "1", "-c:v", "mjpeg", "-q:v", "2", "-update", "1", str(target)], check=True)
    if not target.is_file() or not target.stat().st_size:
        raise ValueError("cover decoding produced no image")
    return target
