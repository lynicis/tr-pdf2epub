"""EPUB 3 (+ EPUB 2 NCX fallback) builder using EbookLib."""

from __future__ import annotations

import logging
import mimetypes
import os
import zipfile
from html import escape
from io import BytesIO
from pathlib import Path

from ebooklib import epub
from PIL import Image

from pdf2epub.config import EpubConfig
from pdf2epub.models import Chapter
from pdf2epub.online_metadata import fetch_book_metadata
from pdf2epub.structure import build_chapters, infer_book_metadata
from pdf2epub.workspace import BookWorkspace

logger = logging.getLogger(__name__)

BOOK_CSS = """\
@charset "UTF-8";

body {
    font-family: Georgia, "Times New Roman", serif;
    line-height: 1.55;
    margin: 0;
    padding: 0 0.5em;
    hyphens: auto;
    -webkit-hyphens: auto;
}

h1, h2, h3 {
    line-height: 1.25;
    margin-top: 1.4em;
    margin-bottom: 0.7em;
    page-break-after: avoid;
    break-after: avoid;
}

h1 {
    font-size: 1.5em;
    text-align: center;
}

h2 {
    font-size: 1.25em;
}

p {
    margin: 0 0 0.65em 0;
    text-indent: 1.2em;
    text-align: justify;
    orphans: 2;
    widows: 2;
}

h1 + p, h2 + p, h3 + p, figure + p {
    text-indent: 0;
}

figure.book-figure {
    margin: 1.2em auto;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
}

figure.book-figure img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
}

figcaption {
    font-size: 0.88em;
    font-style: italic;
    margin-top: 0.4em;
    opacity: 0.85;
}

table {
    border-collapse: collapse;
    margin: 1em auto;
    width: 100%;
    font-size: 0.92em;
}

th, td {
    border: 1px solid currentColor;
    padding: 0.35em 0.5em;
    vertical-align: top;
}

a.fnref {
    text-decoration: none;
    font-size: 0.78em;
    vertical-align: super;
    padding-left: 0.1em;
}

section.footnotes {
    margin-top: 2em;
    padding-top: 0.8em;
    border-top: 1px solid currentColor;
    font-size: 0.88em;
}

aside.footnote p {
    text-indent: 0;
    margin-bottom: 0.4em;
}

a.fnback {
    text-decoration: none;
    font-weight: bold;
}
"""


def _guess_media_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _load_cover_bytes(path: Path | None) -> tuple[bytes, str] | None:
    if path and path.is_file():
        return path.read_bytes(), f"cover{path.suffix.lower() or '.jpg'}"
    return None


def _ensure_epub_namespace_in_archive(epub_path: Path) -> None:
    """Ensure every content XHTML file declares xmlns:epub and preserves epub:type."""
    tmp_path = epub_path.with_suffix(".epub.fix.tmp")
    ns_attr = 'xmlns:epub="http://www.idpf.org/2007/ops"'
    with zipfile.ZipFile(epub_path, "r") as zin, zipfile.ZipFile(tmp_path, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "mimetype":
                info = zipfile.ZipInfo("mimetype")
                info.compress_type = zipfile.ZIP_STORED
                zout.writestr(info, data)
                continue
            if item.filename.endswith(".xhtml") and b"epub:type=" in data and ns_attr.encode() not in data:
                text = data.decode("utf-8")
                text = text.replace("<html ", f"<html {ns_attr} ", 1)
                data = text.encode("utf-8")
            zout.writestr(item, data)
    os.replace(tmp_path, epub_path)


def _optimize_image_bytes(raw: bytes, max_px: int = 1600) -> bytes:
    """Safety pass ensuring embedded cover images stay lean."""
    try:
        with Image.open(BytesIO(raw)) as img:
            w, h = img.size
            if max(w, h) <= max_px:
                return raw
            ratio = max_px / float(max(w, h))
            resized = img.convert("RGB").resize(
                (max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))),
                Image.LANCZOS,
            )
            buf = BytesIO()
            resized.save(buf, format="JPEG", quality=88, optimize=True)
            return buf.getvalue()
    except Exception:
        return raw


def build_epub(
    workspace: BookWorkspace,
    output_epub: Path,
    config: EpubConfig | None = None,
    pdf_meta: dict[str, str] | None = None,
) -> tuple[Path, dict[int, list[str]]]:
    """Build a reflowable EPUB 3 (+ EPUB 2 NCX) file from a BookWorkspace."""
    cfg = config or EpubConfig()
    manifest = workspace.load_manifest()
    if manifest is None:
        raise FileNotFoundError(f"No manifest.json found in workspace: {workspace.root_dir}")

    pages = workspace.load_all_pages()
    metadata = infer_book_metadata(manifest, pages, cfg, pdf_meta=pdf_meta)
    manual_cover = Path(cfg.cover_path) if cfg.cover_path else None
    if manual_cover and not manual_cover.is_file():
        manual_cover = None
    online = None
    online_cover = None
    if cfg.fetch_metadata:
        match = fetch_book_metadata(metadata, pages, fetch_cover=manual_cover is None)
        if match:
            online, online_cover = match
            if not (cfg.title or "").strip():
                metadata.title = online.title
            if online.author and not (cfg.author or "").strip():
                metadata.author = online.author
        else:
            logger.warning("No unambiguous online edition found for %s; using local metadata.", metadata.title)

    chapters, unmatched_footnotes = build_chapters(pages, cfg)

    if not chapters:
        chapters = [
            Chapter(
                index=1,
                title=metadata.title,
                slug="icerik",
                html_body=f"<h1>{escape(metadata.title)}</h1><p></p>",
            )
        ]

    book = epub.EpubBook()
    book.set_identifier(metadata.identifier)
    book.set_title(metadata.title)
    book.set_language(metadata.language)
    book.add_author(metadata.author)
    if online:
        for name, value in (("publisher", online.publisher), ("date", online.publication_date)):
            if value:
                book.add_metadata("DC", name, value)
        if online.isbn and (isbn_urn := f"urn:isbn:{online.isbn}") != metadata.identifier:
            book.add_metadata("DC", "identifier", isbn_urn)

    # CSS item (no hardcoded text/bg colors so e-reader dark mode works cleanly)
    css_item = epub.EpubItem(
        uid="style_book",
        file_name="styles/book.css",
        media_type="text/css",
        content=BOOK_CSS.encode("utf-8"),
    )
    book.add_item(css_item)

    # Cover image
    cover_info = _load_cover_bytes(manual_cover)
    if cover_info is None and online_cover is None and metadata.cover_filename:
        cover_info = _load_cover_bytes(workspace.figures_dir / metadata.cover_filename)
    has_cover = cover_info is not None or online_cover is not None
    if cover_info is not None:
        cover_bytes, cover_name = cover_info
        book.set_cover(f"images/{cover_name}", _optimize_image_bytes(cover_bytes), create_page=True)
    elif online_cover is not None:
        book.set_cover("images/cover.jpg", online_cover, create_page=True)

    # Embedded figures referenced across chapters
    added_images: set[str] = set()
    for ch in chapters:
        for fname in ch.figure_filenames:
            if fname in added_images:
                continue
            fig_path = workspace.figures_dir / fname
            if not fig_path.exists():
                continue
            img_item = epub.EpubImage(
                uid=f"img_{len(added_images) + 1:04d}",
                file_name=f"images/{fname}",
                media_type=_guess_media_type(fname),
                content=fig_path.read_bytes(),
            )
            book.add_item(img_item)
            added_images.add(fname)

    # Chapter XHTML items
    epub_chapters: list[epub.EpubHtml] = []
    for ch in chapters:
        file_name = f"ch_{ch.index:03d}_{ch.slug}.xhtml"
        xhtml_item = epub.EpubHtml(
            title=ch.title,
            file_name=file_name,
            lang=metadata.language,
        )
        xhtml_item.content = (
            f'<html xmlns="http://www.w3.org/1999/xhtml" '
            f'xmlns:epub="http://www.idpf.org/2007/ops" '
            f'xml:lang="{metadata.language}" lang="{metadata.language}">'
            f"<head><title>{ch.title}</title></head>"
            f"<body>{ch.html_body}</body></html>"
        ).encode()
        xhtml_item.add_item(css_item)
        book.add_item(xhtml_item)
        epub_chapters.append(xhtml_item)

    # Navigable TOC (EPUB 3 nav.xhtml + EPUB 2 toc.ncx fallback)
    book.toc = tuple(epub_chapters)
    book.add_item(epub.EpubNcx())
    nav_item = epub.EpubNav()
    nav_item.add_item(css_item)
    book.add_item(nav_item)

    spine: list[object] = []
    if has_cover:
        spine.append("cover")
    spine.append("nav")
    spine.extend(epub_chapters)
    book.spine = spine

    output_epub.parent.mkdir(parents=True, exist_ok=True)
    tmp_epub = output_epub.with_suffix(".epub.tmp")
    epub.write_epub(str(tmp_epub), book, {})
    _ensure_epub_namespace_in_archive(tmp_epub)
    os.replace(tmp_epub, output_epub)

    return output_epub, unmatched_footnotes
