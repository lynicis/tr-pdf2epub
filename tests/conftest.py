"""Synthetic Turkish PDF and image fixtures for local CPU tests."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw


def _make_text_lines_image(
    size: tuple[int, int] = (700, 1000),
    bg: tuple[int, int, int] = (248, 245, 236),
    lines: int = 24,
) -> Image.Image:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    y = 80
    step = max(20, (size[1] - 160) // max(1, lines))
    for i in range(lines):
        # Draw horizontal text-like bar segments with varied word lengths
        x = 70
        while x < size[0] - 90:
            seg = 40 + ((i * 17 + x) % 70)
            draw.rectangle([x, y, min(size[0] - 70, x + seg), y + 9], fill=(35, 35, 35))
            x += seg + 14
        y += step
    return img


@pytest.fixture
def sample_turkish_pdf(tmp_path: Path) -> Path:
    """Create a 3-page PDF with Turkish diacritics, chapter markers, and an embedded image."""
    pdf_path = tmp_path / "ornek_turkce_kitap.pdf"
    doc = pymupdf.open()

    # Page 1: Cover-like / title page
    p1 = doc.new_page(width=420, height=600)
    p1.insert_text((72, 160), "İSTANBUL HATIRALARI", fontsize=22)
    p1.insert_text((72, 210), "Örnek Yazar", fontsize=14)
    p1.draw_rect(pymupdf.Rect(72, 250, 348, 520), color=(0.2, 0.3, 0.6), fill=(0.2, 0.4, 0.7))

    # Page 2: Body prose with Turkish characters
    p2 = doc.new_page(width=420, height=600)
    p2.insert_text(
        (50, 80),
        "Birinci bölümde güneş ışığı Boğaz'ın sularında parlarken,\n"
        "şehirdeki bütün ışıklar yavaşça sönüyordu. Çağrı ve Şule\n"
        "ağaçların altında yürüyerek İstanbul'a doğru ilerledi.",
        fontsize=11,
    )

    # Page 3: Illustrated page with figure
    p3 = doc.new_page(width=420, height=600)
    p3.insert_text((50, 80), "İkinci bölümde eski bir harita ve fotoğraf bulunur.", fontsize=11)
    p3.draw_rect(pymupdf.Rect(80, 140, 340, 360), color=(0.7, 0.1, 0.1), fill=(0.8, 0.3, 0.2))

    doc.set_metadata({"title": "İstanbul Hatıraları", "author": "Örnek Yazar"})
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def synthetic_spread_image() -> Image.Image:
    """Create a wide 2-page scanned spread with a dark spine shadow gutter in the center."""
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (250, 248, 242))
    draw = ImageDraw.Draw(img)

    # Left page ink bars
    for y in range(100, 900, 34):
        draw.rectangle([90, y, 710, y + 10], fill=(40, 40, 40))

    # Right page ink bars
    for y in range(100, 900, 34):
        draw.rectangle([890, y, 1510, y + 10], fill=(40, 40, 40))

    # Dark spine gutter near center (slightly off-center at x=792)
    draw.rectangle([782, 0, 802, h], fill=(70, 68, 65))
    return img


@pytest.fixture
def synthetic_skewed_page() -> Image.Image:
    """Create a crisp page rotated by 2.5 degrees to test deskew recovery."""
    base = _make_text_lines_image(size=(700, 1000), bg=(255, 255, 255), lines=26)
    return base.rotate(-2.5, resample=Image.BICUBIC, fillcolor=(255, 255, 255))


@pytest.fixture
def synthetic_illustrated_page() -> Image.Image:
    """Create a page with text area and a colorful illustration box."""
    img = Image.new("RGB", (800, 1100), (252, 250, 245))
    draw = ImageDraw.Draw(img)
    for y in range(80, 260, 30):
        draw.rectangle([70, y, 730, y + 9], fill=(30, 30, 30))
    # Colored figure box
    draw.rectangle([140, 320, 660, 720], fill=(45, 110, 180), outline=(20, 40, 80), width=4)
    draw.ellipse([280, 400, 520, 640], fill=(230, 175, 50))
    for y in range(790, 980, 30):
        draw.rectangle([70, y, 730, y + 9], fill=(30, 30, 30))
    return img
