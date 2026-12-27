"""Tests for GPU profiles, Qwen3-VL / Chandra adapters, degeneration retries, and QA reports."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from pdf2epub.config import OCRConfig, PreprocessConfig, detect_gpu_profile
from pdf2epub.layout import LayoutBox
from pdf2epub.models import BoundingBox, PageOCRResult, PageQAFlags
from pdf2epub.ocr.base import detect_degeneration
from pdf2epub.ocr.chandra import ChandraBackend, parse_chandra_blocks
from pdf2epub.ocr.qwen3_vl import Qwen3VLBackend
from pdf2epub.preprocess import PreprocessedPage
from pdf2epub.qa import generate_qa_reports
from pdf2epub.workspace import BookWorkspace


def test_detect_gpu_profile_tiers():
    l4 = detect_gpu_profile(vram_gb_override=24.0)
    assert "FP8" in l4.qwen_model_id
    assert l4.dtype == "auto"

    a100_40 = detect_gpu_profile(vram_gb_override=40.0)
    assert "FP8" not in a100_40.qwen_model_id
    assert a100_40.dtype == "bfloat16"

    a100_80 = detect_gpu_profile(vram_gb_override=80.0)
    assert "FP8" not in a100_80.qwen_model_id
    assert a100_80.max_model_len == 16384


def test_detect_degeneration():
    assert detect_degeneration("", is_blank_image=False) == "empty_on_nonblank"
    assert detect_degeneration("", is_blank_image=True) is None
    loop = ("Aynı cümle sürekli tekrar ediyor. " * 10)
    assert detect_degeneration(loop, is_blank_image=False) == "repetition_loop"
    repeated_lines = "\n".join(["Tekrar satırı"] * 7)
    assert detect_degeneration(repeated_lines, is_blank_image=False) == "repetition_loop"
    clean = "İstanbul Boğazı'nda gün batarken vapurlar karşı kıyıya geçiyordu."
    assert detect_degeneration(clean, is_blank_image=False) is None


class _FakeDetector:
    def __init__(self, boxes: list[LayoutBox]) -> None:
        self._boxes = boxes

    def load(self) -> None:
        pass

    def detect(self, image: Image.Image) -> list[LayoutBox]:
        return self._boxes

    def unload(self) -> None:
        pass


def test_qwen3_backend_inline_and_fallback_figures(
    tmp_path: Path, synthetic_illustrated_page: Image.Image
):
    boxes = [
        LayoutBox("figure", BoundingBox(x0=140, y0=320, x1=660, y1=720), 0.95),
        LayoutBox("figure", BoundingBox(x0=140, y0=740, x1=400, y1=900), 0.90),
    ]
    calls = {"n": 0}

    def fake_gen(images, prompts, sampling):
        calls["n"] += 1
        # Simulate degeneration on first attempt, then valid output that places only FIGURE_1
        if calls["n"] == 1:
            return ["kısa"]
        assert "[FIGURE_1]" in prompts[0] and "[FIGURE_2]" in prompts[0]
        return [
            "# Bölüm\n\nMetin başlangıcı.\n\n[FIGURE_1]\n\nŞekil 1 altı yazısı."
        ]

    backend = Qwen3VLBackend(
        ocr_config=OCRConfig(max_retries=2),
        preprocess_config=PreprocessConfig(),
        gpu_profile=detect_gpu_profile(24.0),
        layout_detector=_FakeDetector(boxes),
        generate_fn=fake_gen,
    )
    pp = PreprocessedPage(
        page_index=2,
        source_pdf_page=2,
        spread_side=None,
        display_image=synthetic_illustrated_page,
        ocr_image=synthetic_illustrated_page,
        deskew_angle=0.0,
        is_blank=False,
    )
    figs_dir = tmp_path / "figures"
    results = backend.ocr_batch([pp], figs_dir)
    assert len(results) == 1
    res = results[0]
    assert res.status == "ok"
    assert res.qa.retried is True
    assert res.qa.retry_count == 1
    assert res.qa.unplaced_figures == 1
    assert "![](figures/p0002_fig01.jpg)" in res.markdown
    assert "![](figures/p0002_fig02.jpg)" in res.markdown
    assert (figs_dir / "p0002_fig01.jpg").exists()
    assert (figs_dir / "p0002_fig02.jpg").exists()
    assert res.figures[0].placed_inline is True
    assert res.figures[1].placed_inline is False


def test_chandra_backend_parses_layout_blocks(
    tmp_path: Path, synthetic_illustrated_page: Image.Image
):
    chandra_html = """
    <div data-bbox="50 20 950 60" data-label="page-header">Üst Bilgi</div>
    <div data-bbox="80 80 920 140" data-label="title">BİRİNCİ BÖLÜM</div>
    <div data-bbox="80 160 920 260" data-label="text">Çağdaş Türk edebiyatında önemli bir dönüm noktasıdır.</div>
    <div data-bbox="175 290 825 655" data-label="image"></div>
    <div data-bbox="175 660 825 700" data-label="caption">Şekil 1: Mavi tablo</div>
    <div data-bbox="80 860 920 920" data-label="footnote">1. Arşiv belgesinden alınmıştır.</div>
    <div data-bbox="450 940 550 980" data-label="page-footer">12</div>
    """

    blocks = parse_chandra_blocks(chandra_html, synthetic_illustrated_page.size)
    assert len(blocks) == 7
    # 175/1000 * 800 = 140
    assert blocks[3].bbox.x0 == 140

    backend = ChandraBackend(
        ocr_config=OCRConfig(),
        preprocess_config=PreprocessConfig(),
        gpu_profile=detect_gpu_profile(40.0),
        generate_fn=lambda imgs, prompts, sampling: [chandra_html],
    )
    pp = PreprocessedPage(
        page_index=1,
        source_pdf_page=1,
        spread_side=None,
        display_image=synthetic_illustrated_page,
        ocr_image=synthetic_illustrated_page,
        deskew_angle=0.0,
        is_blank=False,
    )
    figs_dir = tmp_path / "figs"
    res = backend.ocr_batch([pp], figs_dir)[0]
    assert res.status == "ok"
    assert res.detected_headers == ["Üst Bilgi"]
    assert res.detected_footers == ["12"]
    assert "Üst Bilgi" not in res.markdown
    assert "# BİRİNCİ BÖLÜM" in res.markdown
    assert "![Şekil 1: Mavi tablo](figures/p0001_fig01.jpg)" in res.markdown
    assert "[^1]: Arşiv belgesinden alınmıştır." in res.markdown
    assert (figs_dir / "p0001_fig01.jpg").exists()


def test_qa_review_html_includes_only_flagged_pages(tmp_path: Path):
    ws = BookWorkspace(tmp_path / "work" / "kitap")
    ws.load_or_init_manifest("kitap", "kitap.pdf", 2, "qwen3-vl", "Test Kitap")
    p_ok = PageOCRResult(
        page_index=1,
        source_pdf_page=1,
        backend="qwen3-vl",
        markdown="Temiz normal sayfa içeriği burada yer alıyor ve oldukça uzun.",
        qa=PageQAFlags(),
    )
    p_bad = PageOCRResult(
        page_index=2,
        source_pdf_page=2,
        backend="qwen3-vl",
        markdown="Sorunlu sayfa metni",
        qa=PageQAFlags(retried=True, retry_count=1, low_density=True),
    )
    ws.save_page_result(p_ok, thumbnail_source=Image.new("RGB", (100, 140), (255, 255, 255)))
    ws.save_page_result(p_bad, thumbnail_source=Image.new("RGB", (100, 140), (240, 240, 240)))

    report = generate_qa_reports(ws, [p_ok, p_bad], unmatched_footnotes={2: ["ref:[^3]"]})
    assert report["flagged_pages"] == [2]
    review_html = ws.review_html_path.read_text(encoding="utf-8")
    assert "Page 2" in review_html
    assert "Page 1" not in review_html
    assert "ref:[^3]" in review_html
    assert "data:image/jpeg;base64," in review_html


def test_qwen3_strips_hallucinated_meta_footnotes(
    tmp_path: Path, synthetic_illustrated_page: Image.Image
):
    sample_output = (
        "Sevgili kardeşim Felix,[^1] bugün mektubunu aldım.\n\n"
        "[^1]: Felix Stone, yazarın ağabeyidir.\n\n"
        "[^2]: Bu metin, orijinal kitap sayfasından doğrudan alınmıştır ve herhangi bir düzenleme yapılmamıştır."
    )
    backend = Qwen3VLBackend(
        ocr_config=OCRConfig(max_retries=0),
        preprocess_config=PreprocessConfig(),
        gpu_profile=detect_gpu_profile(24.0),
        layout_detector=_FakeDetector([]),
        generate_fn=lambda imgs, prompts, sampling: [sample_output],
    )
    pp = PreprocessedPage(
        page_index=1,
        source_pdf_page=1,
        spread_side=None,
        display_image=synthetic_illustrated_page,
        ocr_image=synthetic_illustrated_page,
        deskew_angle=0.0,
        is_blank=False,
    )
    res = backend.ocr_batch([pp], tmp_path / "figs")[0]
    assert "Felix Stone, yazarın ağabeyidir." in res.markdown
    assert "orijinal kitap sayfasından doğrudan alınmıştır" not in res.markdown
