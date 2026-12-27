"""Pure NumPy + Pillow scan preprocessing for Turkish book PDFs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

from pdf2epub.config import PreprocessConfig


@dataclass
class PreprocessedPage:
    page_index: int
    source_pdf_page: int
    spread_side: Literal["L", "R"] | None
    display_image: Image.Image
    ocr_image: Image.Image
    deskew_angle: float
    is_blank: bool
    embedded_text: str | None = None


def _otsu_threshold(gray: np.ndarray) -> int:
    """Compute Otsu threshold for a uint8 grayscale array."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 128

    sum_total = float(np.dot(np.arange(256), hist))
    sum_bg = 0.0
    weight_bg = 0.0
    max_var = -1.0
    threshold = 128

    for t in range(256):
        weight_bg += float(hist[t])
        if weight_bg == 0.0:
            continue
        weight_fg = float(total) - weight_bg
        if weight_fg == 0.0:
            break
        sum_bg += float(t) * float(hist[t])
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t
    return threshold


def detect_and_split_spread(
    image: Image.Image, aspect_threshold: float = 1.22
) -> list[tuple[Literal["L", "R"] | None, Image.Image]]:
    """Split a landscape 2-page spread along its center gutter into (L, R) pages."""
    width, height = image.size
    if height <= 0 or (width / height) <= aspect_threshold:
        return [(None, image)]

    # Analyze a downscaled grayscale strip in the middle 30% (0.35*W .. 0.65*W)
    scale_w = min(800, width)
    scale_h = max(1, int(round(height * (scale_w / width))))
    small_gray = np.asarray(
        image.convert("L").resize((scale_w, scale_h), Image.BILINEAR),
        dtype=np.float32,
    )

    x_start = int(scale_w * 0.35)
    x_end = int(scale_w * 0.65)
    mid = scale_w / 2.0
    region = small_gray[:, x_start:x_end]

    # Ignore extreme top/bottom borders when scoring vertical gutter
    y0 = int(scale_h * 0.08)
    y1 = max(y0 + 1, int(scale_h * 0.92))
    region_inner = region[y0:y1, :]

    col_means = region_inner.mean(axis=0)
    col_stds = region_inner.std(axis=0)
    col_ink = (region_inner < 170.0).mean(axis=0)

    # Smooth profiles slightly so single-pixel specks don't pull the split
    kernel_size = max(3, int(scale_w * 0.012) | 1)
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    smooth_mean = np.convolve(col_means, kernel, mode="same")
    smooth_std = np.convolve(col_stds, kernel, mode="same")
    smooth_ink = np.convolve(col_ink, kernel, mode="same")

    # Normalize scores to [0, 1]
    xs = np.arange(x_start, x_end, dtype=np.float32)
    center_penalty = ((xs - mid) / max(1.0, (x_end - x_start) * 0.5)) ** 2

    mean_norm = (smooth_mean - smooth_mean.min()) / max(
        1e-5, smooth_mean.max() - smooth_mean.min()
    )
    std_norm = (smooth_std - smooth_std.min()) / max(
        1e-5, smooth_std.max() - smooth_std.min()
    )
    ink_norm = (smooth_ink - smooth_ink.min()) / max(
        1e-5, smooth_ink.max() - smooth_ink.min()
    )

    # Either a bright low-variance white gutter OR a dark uniform spine shadow valley
    white_gutter_score = mean_norm * 1.1 + (1.0 - std_norm) * 0.9 + (1.0 - ink_norm) * 1.0
    dark_spine_score = (1.0 - mean_norm) * 1.3 + (1.0 - std_norm) * 0.9
    gutter_score = np.maximum(white_gutter_score, dark_spine_score) - 0.8 * center_penalty

    best_rel = int(np.argmax(gutter_score))
    split_x = int(round((x_start + best_rel) * (width / scale_w)))
    split_x = max(int(width * 0.3), min(int(width * 0.7), split_x))

    left_crop = image.crop((0, 0, split_x, height))
    right_crop = image.crop((split_x, 0, width, height))
    return [("L", left_crop), ("R", right_crop)]


def estimate_skew_angle(image: Image.Image, max_angle: float = 4.0) -> float:
    """Estimate page skew angle (degrees) via horizontal projection variance."""
    width, height = image.size
    if width <= 0 or height <= 0:
        return 0.0

    target_w = min(500, width)
    target_h = max(1, int(round(height * (target_w / width))))
    gray = np.asarray(
        image.convert("L").resize((target_w, target_h), Image.BILINEAR),
        dtype=np.uint8,
    )

    # Crop central 85% to reduce margin shadow bias
    mx = int(target_w * 0.075)
    my = int(target_h * 0.075)
    crop = gray[my : target_h - my, mx : target_w - mx]
    if crop.size == 0:
        return 0.0

    thresh = _otsu_threshold(crop)
    ink = (crop < thresh).astype(np.uint8) * 255
    ink_ratio = float(ink.mean() / 255.0)
    if ink_ratio < 0.002 or ink_ratio > 0.65:
        return 0.0

    ink_img = Image.fromarray(ink, mode="L")

    def score(angle: float) -> float:
        rotated = ink_img.rotate(angle, resample=Image.NEAREST, fillcolor=0)
        arr = np.asarray(rotated, dtype=np.float32)
        proj = arr.sum(axis=1)
        return float(np.var(proj))

    coarse_angles = np.arange(-max_angle, max_angle + 0.001, 0.5)
    best_coarse = float(max(coarse_angles, key=score))

    fine_lo = max(-max_angle, best_coarse - 0.5)
    fine_hi = min(max_angle, best_coarse + 0.5)
    fine_angles = np.arange(fine_lo, fine_hi + 0.001, 0.1)
    best_fine = float(max(fine_angles, key=score))
    return round(best_fine, 2)


def deskew_image(
    image: Image.Image, angle: float, min_apply: float = 0.4
) -> Image.Image:
    """Rotate image by angle degrees if magnitude meets min_apply threshold."""
    if abs(angle) < min_apply:
        return image
    return image.rotate(
        angle,
        resample=Image.BICUBIC,
        expand=False,
        fillcolor=(255, 255, 255),
    )


def enhance_for_ocr(image: Image.Image) -> Image.Image:
    """Gently flatten scan lighting and normalize contrast without binarizing.

    Hard thresholding erases small Turkish diacritic dots (i, İ, ö, ü, ç, ş, ğ).
    Soft illumination normalization evens out yellowed/shadowed paper while
    preserving smooth antialiased glyph edges.
    """
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)

    # Estimate low-frequency paper background per RGB channel so yellowed scans neutralize cleanly
    bg_pil = rgb.filter(ImageFilter.GaussianBlur(radius=35))
    bg = np.asarray(bg_pil, dtype=np.float32)

    # Clamp background denominator so dark figures/photos aren't blown out
    bg_safe = np.maximum(bg, 110.0)
    scale = np.clip(248.0 / bg_safe, 0.85, 1.85)
    flattened = np.clip(arr * scale, 0.0, 255.0)

    # Guarded luminance-based contrast stretch that never darkens sparse pages
    lum = (
        0.299 * flattened[:, :, 0]
        + 0.587 * flattened[:, :, 1]
        + 0.114 * flattened[:, :, 2]
    )
    p_lo = float(np.percentile(lum, 0.5))
    p_hi = float(np.percentile(lum, 99.5))
    if p_lo < 180.0 and (p_hi - p_lo) >= 30.0:
        lo = min(p_lo, 140.0)
        hi = max(p_hi, 220.0)
        stretched = np.clip((flattened - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
    else:
        stretched = flattened
    return Image.fromarray(stretched.astype(np.uint8), mode="RGB")


def is_blank_page(image: Image.Image) -> bool:
    """Return True when the central 90% of the page has negligible ink."""
    width, height = image.size
    if width <= 0 or height <= 0:
        return True
    mx = int(width * 0.05)
    my = int(height * 0.05)
    crop = image.convert("L").crop((mx, my, width - mx, height - my))
    arr = np.asarray(crop, dtype=np.uint8)
    if arr.size == 0:
        return True
    ink_fraction = float((arr < 200).mean())
    return ink_fraction < 0.0015


def make_thumbnail(image: Image.Image, max_px: int = 700) -> Image.Image:
    """Create a lean RGB thumbnail for review.html / compare_report.html."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if max(w, h) <= max_px:
        return rgb.copy()
    ratio = max_px / float(max(w, h))
    new_size = (max(1, int(round(w * ratio))), max(1, int(round(h * ratio))))
    return rgb.resize(new_size, Image.LANCZOS)


def preprocess_page(
    raw_image: Image.Image,
    source_pdf_page: int,
    start_logical_index: int,
    config: PreprocessConfig,
    embedded_text: str | None = None,
) -> list[PreprocessedPage]:
    """Run spread splitting, deskewing, gentle OCR enhancement, and blank detection."""
    rgb = raw_image.convert("RGB")
    if config.auto_split_spreads:
        parts = detect_and_split_spread(
            rgb, aspect_threshold=config.spread_aspect_threshold
        )
    else:
        parts = [(None, rgb)]

    results: list[PreprocessedPage] = []
    logical_idx = start_logical_index
    for side, part_img in parts:
        angle = 0.0
        if config.auto_deskew:
            angle = estimate_skew_angle(part_img, max_angle=config.deskew_max_angle)
            display_img = deskew_image(
                part_img, angle, min_apply=config.deskew_min_apply
            )
        else:
            display_img = part_img

        blank = is_blank_page(display_img)
        if config.enhance_for_ocr and not blank:
            ocr_img = enhance_for_ocr(display_img)
        else:
            ocr_img = display_img

        # Only attach embedded text when page wasn't split into L/R spreads
        page_embedded = embedded_text if side is None else None

        results.append(
            PreprocessedPage(
                page_index=logical_idx,
                source_pdf_page=source_pdf_page,
                spread_side=side,
                display_image=display_img,
                ocr_image=ocr_img,
                deskew_angle=angle if abs(angle) >= config.deskew_min_apply else 0.0,
                is_blank=blank,
                embedded_text=page_embedded,
            )
        )
        logical_idx += 1

    return results
