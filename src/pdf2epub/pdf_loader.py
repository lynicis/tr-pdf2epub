"""PDF rendering, page-range parsing, and metadata extraction via PyMuPDF."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pymupdf
from PIL import Image


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page range spec like '1-15,20,25-30' into sorted unique ints."""
    if total_pages <= 0:
        return []
    if not spec or not spec.strip():
        return list(range(1, total_pages + 1))

    selected: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            if len(pieces) != 2 or not pieces[0].strip() or not pieces[1].strip():
                raise ValueError(f"Invalid page range token: {token!r}")
            start = int(pieces[0].strip())
            end = int(pieces[1].strip())
            if start > end:
                raise ValueError(f"Page range start > end: {token!r}")
            if start < 1 or end > total_pages:
                raise ValueError(
                    f"Page range {token!r} out of bounds for PDF with {total_pages} pages"
                )
            selected.update(range(start, end + 1))
        else:
            page_num = int(token)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} out of bounds for PDF with {total_pages} pages"
                )
            selected.add(page_num)

    if not selected:
        raise ValueError(f"Page range specification {spec!r} selected no pages")
    return sorted(selected)


def get_pdf_page_count(pdf_path: Path) -> int:
    with pymupdf.open(str(pdf_path)) as doc:
        return int(doc.page_count)


def extract_pdf_metadata(pdf_path: Path) -> dict[str, str]:
    """Extract clean title and author strings from PDF metadata."""
    with pymupdf.open(str(pdf_path)) as doc:
        meta = doc.metadata or {}
    title = str(meta.get("title") or "").strip()
    author = str(meta.get("author") or "").strip()
    return {"title": title, "author": author}


def is_embedded_text_usable(text: str) -> bool:
    """Return True only when an embedded PDF text layer looks clean and non-garbled."""
    if not text:
        return False
    compact = "".join(ch for ch in text if not ch.isspace())
    if len(compact) < 40:
        return False

    # Check for Unicode replacement chars or broken CID markers
    bad_chars = compact.count("\ufffd")
    cid_hits = len(re.findall(r"\(cid:\d+\)", text))
    control_chars = sum(
        1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
    )
    if (bad_chars + control_chars + cid_hits * 5) / max(1, len(compact)) >= 0.02:
        return False

    alpha_count = sum(1 for ch in compact if ch.isalpha())
    return (alpha_count / len(compact)) >= 0.45


def iter_pdf_pages(
    pdf_path: Path,
    dpi: int = 250,
    pages: list[int] | None = None,
    extract_embedded_text: bool = False,
) -> Iterator[tuple[int, Image.Image, str | None]]:
    """Yield (source_pdf_page_1based, rgb_pil_image, optional_embedded_text)."""
    with pymupdf.open(str(pdf_path)) as doc:
        total = int(doc.page_count)
        selected = pages if pages is not None else list(range(1, total + 1))
        for page_num in selected:
            if page_num < 1 or page_num > total:
                raise ValueError(
                    f"Page {page_num} out of bounds for PDF with {total} pages"
                )
            page = doc[page_num - 1]
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            image = pix.pil_image().convert("RGB")
            embedded: str | None = None
            if extract_embedded_text:
                raw_text = str(page.get_text("text", sort=True) or "")
                embedded = raw_text if raw_text.strip() else None
            yield page_num, image, embedded
