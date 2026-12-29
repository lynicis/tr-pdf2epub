from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from zipfile import ZipFile

import pytest
from lxml import etree
from PIL import Image
from typer.testing import CliRunner

from pdf2epub.cli import app
from pdf2epub.models import PageOCRResult
from pdf2epub.workspace import BookWorkspace

TITLE = "Kürk Mantolu Madonna"
AUTHOR = "Sabahattin Ali"
ISBN = "9789750739248"
OTHER_ISBN = "9780141981277"
IMAGE_URL = "https://m.media-amazon.com/images/example.jpg"


@pytest.fixture
def workspace(tmp_path: Path) -> BookWorkspace:
    ws = BookWorkspace(tmp_path / "madonna")
    ws.load_or_init_manifest(
        book_slug="madonna", source_pdf="offline.pdf", total_source_pages=1,
        backend="chandra", title=TITLE, author=AUTHOR,
    )
    ws.save_page_result(PageOCRResult(
        page_index=1, source_pdf_page=1, backend="chandra", markdown="# Bölüm\n\nMetin.",
    ))
    return ws


def _cover(color: str, fmt: str = "PNG") -> bytes:
    image = Image.new("RGB", (5, 8), color)
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def _build(ws: BookWorkspace, out: Path, *args: str, pdf: Path | None = None) -> tuple[dict, bytes | None]:
    if pdf is not None:
        command = ["convert", str(pdf), "-w", str(ws.root_dir.parent), "--backend", "chandra", "--pages", "1"]
    else:
        command = ["build-epub", str(ws.root_dir)]
    result = CliRunner().invoke(app, [*command, "-o", str(out), *args])
    assert result.exit_code == 0, result.output
    with ZipFile(out / "madonna.epub") as zf:
        package = etree.fromstring(zf.read("EPUB/content.opf"))
        dc = "{http://purl.org/dc/elements/1.1/}"
        meta = {
            name: [item.text for item in package.iter(dc + name)]
            for name in ("title", "creator", "publisher", "date", "identifier")
        }
        covers = package.xpath("//*[local-name()='item'][@properties='cover-image']/@href")
        if covers:
            assert covers[0].endswith(".jpg")
        return meta, zf.read("EPUB/" + covers[0]) if covers else None


def _goodreads(isbn: str, title: str = TITLE, author: str = AUTHOR) -> bytes:
    data = {
        "@type": "Book", "name": title, "author": [{"name": author}], "isbn": isbn,
        "image": IMAGE_URL, "publisher": {"name": "Can Yayınları"}, "datePublished": "2020-08-01",
    }
    return f'<script type="application/ld+json">{json.dumps(data)}</script>'.encode()


@pytest.mark.parametrize("source", ["kobo", "amazon", "goodreads"])
def test_fetch_metadata_embeds_edition_and_valid_cover(
    monkeypatch, workspace, tmp_path, sample_turkish_pdf, source,
):
    from pdf2epub import online_metadata

    # The scan's ISBN-10 must match the ISBN-13 returned by the provider.
    workspace.page_md_path(1).write_text("ISBN: 975-07-3924-8", encoding="utf-8")
    product_paths = {"kobo": "/tr/en/ebook/madonna", "amazon": "/dp/9750739248", "goodreads": "/book/show/42"}
    pages = {
        "kobo": f'''<div data-testid="book-metadata-details">
            <h1 data-testid="book-title">{TITLE}</h1><a href="/tr/en/author/ali">{AUTHOR}</a>
            <img data-testid="cover" src="{IMAGE_URL}"></div>
            <div data-testid="product-detail-book-about-details"><ul>
            <li><span>ISBN:</span><span>{ISBN}</span></li>
            <li><span>Publisher:</span><span>Can Yayınları</span></li>
            <li><span>Release date:</span><span>August 1, 2020</span></li></ul></div>'''.encode(),
        "amazon": f'''<span id="productTitle">{TITLE}</span><div id="bylineInfo">
            <span class="author"><a>{AUTHOR}</a> (Yazar)</span></div>
            <img id="landingImage" src="{IMAGE_URL}"><div id="detailBullets_feature_div"><ul>
            <li><span class="a-list-item"><span class="a-text-bold">ISBN-13:</span><span>{ISBN}</span></span></li>
            <li><span class="a-list-item"><span class="a-text-bold">Yayıncı:</span><span>Can Yayınları</span></span></li>
            <li><span class="a-list-item"><span class="a-text-bold">Yayınlanma Tarihi:</span><span>1 Ağustos 2020</span></span></li>
            </ul></div>'''.encode(),
        "goodreads": _goodreads(ISBN),
    }

    def get(url, *, max_bytes):
        if url == IMAGE_URL:
            return _cover("red")
        parsed = urlsplit(url)
        if source not in parsed.hostname:
            raise URLError("blocked")
        if parsed.path == product_paths[source]:
            return pages[source]
        if parsed.path in ("/tr/en/search", "/s", "/search") and ISBN in parsed.query:
            return f'<a href="{product_paths[source]}?tracking=abc">{TITLE}</a>'.encode()
        raise URLError("not found")

    monkeypatch.setattr(online_metadata, "_get", get)
    pdf = None
    if source == "amazon":
        pdf = tmp_path / "madonna.pdf"
        pdf.write_bytes(sample_turkish_pdf.read_bytes())
    meta, cover = _build(workspace, tmp_path, "--fetch-metadata", pdf=pdf)
    assert meta["publisher"] == ["Can Yayınları"]
    assert meta["date"] == ["2020-08-01"]
    assert "urn:isbn:9789750739248" in meta["identifier"]
    assert cover is not None
    with Image.open(BytesIO(cover)) as image:
        assert image.format == "JPEG"
        r, g, b = image.getpixel((2, 2))
        assert r > 240 and g < 15 and b < 15


@pytest.mark.parametrize("scenario", [
    "offline", "wrong-author", "ambiguous", "ambiguous-isbn", "wrong-isbn",
    "invalid-cover", "manual", "opt-out",
])
def test_local_metadata_and_cover_are_safe_fallbacks(monkeypatch, workspace, tmp_path, scenario):
    from pdf2epub import online_metadata

    # Use an ISBN match independent of title/author for the override test.
    if scenario in {"manual", "wrong-isbn", "ambiguous-isbn"}:
        isbn_text = f"ISBN {ISBN}"
        if scenario == "ambiguous-isbn":
            isbn_text += f"\nISBN {OTHER_ISBN}"
        workspace.page_md_path(1).write_text(isbn_text, encoding="utf-8")
    manifest = workspace.load_manifest()
    manifest.metadata.cover_filename = "local.jpg"
    workspace.save_manifest(manifest)
    local = _cover("blue", "JPEG")
    (workspace.figures_dir / "local.jpg").write_bytes(local)
    explicit = tmp_path / "explicit.jpg"
    explicit.write_bytes(_cover("green", "JPEG"))

    def get(url, *, max_bytes):
        if scenario == "opt-out" or (scenario == "manual" and url == IMAGE_URL):
            pytest.fail("network not needed for this request")
        if url == IMAGE_URL:
            return b"<html>not an image</html>"
        parsed = urlsplit(url)
        if parsed.hostname != "www.goodreads.com" or scenario == "offline":
            raise URLError("offline")
        if parsed.path == "/book/show/1":
            isbn = OTHER_ISBN if scenario == "wrong-isbn" else ISBN
            author = "Another Author" if scenario == "wrong-author" else AUTHOR
            return _goodreads(isbn, author=author)
        if parsed.path == "/book/show/2":
            return _goodreads(OTHER_ISBN)
        links = '<a href="/book/show/1">First</a>'
        if scenario == "ambiguous":
            links += '<a href="/book/show/2">Second</a>'
        return links.encode()

    monkeypatch.setattr(online_metadata, "_get", get)
    args = [] if scenario == "opt-out" else ["--fetch-metadata"]
    if scenario == "manual":
        args += ["--title", "My Title", "--author", "My Author", "--cover", str(explicit)]
    meta, cover = _build(workspace, tmp_path, *args)
    assert meta["title"] == (["My Title"] if scenario == "manual" else [TITLE])
    assert meta["creator"] == (["My Author"] if scenario == "manual" else [AUTHOR])
    assert meta["publisher"] == (["Can Yayınları"] if scenario in {"manual", "invalid-cover"} else [])
    assert cover == (explicit.read_bytes() if scenario == "manual" else local)
