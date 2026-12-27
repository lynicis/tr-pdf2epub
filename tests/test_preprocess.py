"""Tests for spread splitting, deskewing, gentle OCR enhancement, and blank detection."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from pdf2epub.config import PreprocessConfig
from pdf2epub.preprocess import (
    detect_and_split_spread,
    enhance_for_ocr,
    estimate_skew_angle,
    is_blank_page,
    preprocess_page,
)


def test_detect_and_split_spread(synthetic_spread_image: Image.Image):
    parts = detect_and_split_spread(synthetic_spread_image, aspect_threshold=1.22)
    assert len(parts) == 2
    assert parts[0][0] == "L"
    assert parts[1][0] == "R"
    # Split should land close to the drawn dark spine at x=792
    left_w = parts[0][1].size[0]
    assert 750 <= left_w <= 840


def test_single_portrait_page_not_split():
    img = Image.new("RGB", (600, 900), (255, 255, 255))
    parts = detect_and_split_spread(img, aspect_threshold=1.22)
    assert len(parts) == 1
    assert parts[0][0] is None


def test_estimate_skew_angle_recovery(synthetic_skewed_page: Image.Image):
    angle = estimate_skew_angle(synthetic_skewed_page, max_angle=4.0)
    # Fixture was rotated by -2.5°, so recovering rotation is ~ +2.5°
    assert abs(angle - 2.5) <= 0.6, f"Expected ~+2.5°, got {angle}"


def test_enhance_for_ocr_is_not_binary():
    # Create yellowed scan page with small antialiased dot (simulating Turkish 'i' dot)
    img = Image.new("RGB", (300, 300), (225, 212, 185))
    draw = ImageDraw.Draw(img)
    draw.ellipse([145, 145, 155, 155], fill=(95, 88, 75))
    draw.rectangle([146, 162, 154, 190], fill=(70, 65, 58))

    enhanced = enhance_for_ocr(img)
    arr = np.asarray(enhanced.convert("L"))
    # Should preserve intermediate grayscale tones (not hard 0/255 binarization)
    unique_vals = np.unique(arr)
    intermediate = unique_vals[(unique_vals > 20) & (unique_vals < 235)]
    assert len(intermediate) >= 2
    # Background should brighten toward white while dot remains distinctly darker
    assert float(arr[20, 20]) > 230.0
    assert float(arr[150, 150]) < 150.0


def test_blank_page_detection():
    white = Image.new("RGB", (500, 700), (255, 255, 255))
    assert is_blank_page(white) is True

    text_img = Image.new("RGB", (500, 700), (255, 255, 255))
    draw = ImageDraw.Draw(text_img)
    for y in range(100, 500, 40):
        draw.rectangle([60, y, 440, y + 10], fill=(20, 20, 20))
    assert is_blank_page(text_img) is False


def test_preprocess_page_preserves_clean_display_image(synthetic_spread_image: Image.Image):
    cfg = PreprocessConfig(auto_split_spreads=True, auto_deskew=False, enhance_for_ocr=True)
    pages = preprocess_page(synthetic_spread_image, source_pdf_page=4, start_logical_index=7, config=cfg)
    assert len(pages) == 2
    assert [p.page_index for p in pages] == [7, 8]
    assert [p.spread_side for p in pages] == ["L", "R"]
    # ocr_image is enhanced; display_image remains un-enhanced original crop
    assert pages[0].display_image is not pages[0].ocr_image
