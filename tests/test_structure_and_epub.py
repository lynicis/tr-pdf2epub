"""Tests for Turkish chapter structure, EPUB 3 footnotes, hand-edits, and valid EPUB archive."""

from __future__ import annotations

import zipfile
from io import BytesIO
from pathlib import Path

from lxml import etree
from PIL import Image

from pdf2epub.config import EpubConfig
from pdf2epub.epub_builder import build_epub
from pdf2epub.models import BoundingBox, FigureRef, PageOCRResult
from pdf2epub.workspace import BookWorkspace


def _make_jpeg_bytes(color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    img = Image.new("RGB", (400, 300), color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_build_epub_full_structure_and_namespaces(tmp_path: Path):
    ws = BookWorkspace(tmp_path / "work" / "ornek-kitap")
    ws.load_or_init_manifest(
        book_slug="ornek-kitap",
        source_pdf="ornek.pdf",
        total_source_pages=4,
        backend="qwen3-vl",
        title="İstanbul Hatıraları",
        author="Örnek Yazar",
    )

    # Save cover figure and inline illustration
    (ws.figures_dir / "p0001_fig01.jpg").write_bytes(_make_jpeg_bytes((30, 60, 140)))
    (ws.figures_dir / "p0003_fig01.jpg").write_bytes(_make_jpeg_bytes((190, 80, 40)))

    pages = [
        PageOCRResult(
            page_index=1,
            source_pdf_page=1,
            backend="qwen3-vl",
            markdown="![Kapak](figures/p0001_fig01.jpg)",
            figures=[
                FigureRef(
                    id="FIGURE_1",
                    filename="p0001_fig01.jpg",
                    bbox=BoundingBox(x0=0, y0=0, x1=400, y1=300),
                )
            ],
            is_cover_candidate=True,
        ),
        PageOCRResult(
            page_index=2,
            source_pdf_page=2,
            backend="qwen3-vl",
            markdown=(
                "İSTANBUL HATIRALARI\n\n"
                "# BİRİNCİ BÖLÜM\n\n"
                "Güneş ışığı Boğaz'ın sularında parlarken[^1] şehir uyanıyordu.\n\n"
                "[^1]: Birinci bölüm dipnot açıklaması.\n\n"
                "2"
            ),
        ),
        PageOCRResult(
            page_index=3,
            source_pdf_page=3,
            backend="qwen3-vl",
            markdown=(
                "İSTANBUL HATIRALARI\n\n"
                "Çağrı ve Şule yürümeye devam etti[^1].\n\n"
                "![Eski fotoğraf](figures/p0003_fig01.jpg)\n\n"
                "[^1]: İkinci sayfa dipnotu (aynı bölümde yeniden numaralanmalı).\n\n"
                "3"
            ),
            figures=[
                FigureRef(
                    id="FIGURE_1",
                    filename="p0003_fig01.jpg",
                    bbox=BoundingBox(x0=10, y0=10, x1=300, y1=250),
                )
            ],
        ),
        PageOCRResult(
            page_index=4,
            source_pdf_page=4,
            backend="qwen3-vl",
            markdown=(
                "İSTANBUL HATIRALARI\n\n"
                "# SONUÇ\n\n"
                "Bilinmeyen dipnot testi[^9].\n\n"
                "4"
            ),
        ),
    ]
    for p in pages:
        ws.save_page_result(p)

    # Simulate user hand-editing page 3 Markdown on Google Drive before build-epub
    md3 = ws.page_md_path(3)
    md3.write_text(
        md3.read_text(encoding="utf-8").replace("Çağrı ve Şule", "EL İLE DÜZELTİLMİŞ ÇAĞRI"),
        encoding="utf-8",
    )

    out_epub = tmp_path / "epubs" / "ornek-kitap.epub"
    built, unmatched = build_epub(ws, out_epub, config=EpubConfig())
    assert built.exists()
    # Page 4 has unmatched ref [^9]
    assert 4 in unmatched and "ref:[^9]" in unmatched[4]

    with zipfile.ZipFile(built, "r") as zf:
        names = set(zf.namelist())
        assert "mimetype" in names
        assert zf.read("mimetype") == b"application/epub+zip"
        assert "META-INF/container.xml" in names

        # Find OPF and verify language == tr
        container = etree.fromstring(zf.read("META-INF/container.xml"))
        opf_path = container.xpath("//*[local-name()='rootfile']/@full-path")[0]
        opf_xml = etree.fromstring(zf.read(opf_path))
        langs = opf_xml.xpath("//*[local-name()='language']/text()")
        assert "tr" in langs

        # Verify NCX and Nav exist
        assert any(n.endswith(".ncx") for n in names)
        assert any(n.endswith("nav.xhtml") for n in names)

        # Verify cover & figure embedded
        assert any("cover" in n and n.endswith(".jpg") for n in names)
        assert any("p0003_fig01.jpg" in n for n in names)

        # Verify CSS does not hardcode background/text colors (dark-mode safe)
        css_name = next(n for n in names if n.endswith("book.css"))
        css_text = zf.read(css_name).decode("utf-8").lower()
        assert "background-color:" not in css_text
        assert "background:" not in css_text

        # Validate every XHTML file is well-formed XML and check chapter content
        chapter_texts = []
        for n in sorted(names):
            if n.endswith(".xhtml"):
                raw = zf.read(n)
                etree.fromstring(raw)  # raises if malformed XML
                chapter_texts.append(raw.decode("utf-8"))

        joined = "\n".join(chapter_texts)
        assert "EL İLE DÜZELTİLMİŞ ÇAĞRI" in joined
        assert 'epub:type="noteref"' in joined
        assert 'epub:type="footnote"' in joined
        assert 'xmlns:epub="http://www.idpf.org/2007/ops"' in joined
        assert "Birinci bölüm dipnot açıklaması." in joined
        assert "İkinci sayfa dipnotu" in joined
        assert "Eski fotoğraf" in joined
        assert "Birinci Bölüm" in joined
