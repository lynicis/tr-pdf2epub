"""A/B comparison runner and 3-column HTML report for Qwen3-VL-8B vs Chandra OCR 2."""

from __future__ import annotations

import base64
import html
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from pdf2epub.config import GpuProfile, PipelineConfig, detect_gpu_profile
from pdf2epub.models import PageOCRResult
from pdf2epub.ocr import OCRBackend, create_backend
from pdf2epub.pdf_loader import get_pdf_page_count, iter_pdf_pages, parse_page_range
from pdf2epub.preprocess import PreprocessedPage, make_thumbnail, preprocess_page
from pdf2epub.workspace import atomic_write_bytes, atomic_write_text


def _summarize_backend(
    name: str, results: list[PageOCRResult], wall_s: float
) -> dict[str, Any]:
    total_chars = sum(len(r.markdown) for r in results)
    total_words = sum(len(r.markdown.split()) for r in results)
    total_figs = sum(len(r.figures) for r in results)
    flagged = [r.page_index for r in results if r.qa.is_flagged]
    retried = [r.page_index for r in results if r.qa.retried]
    failed = [r.page_index for r in results if r.status == "failed"]
    return {
        "backend": name,
        "pages": len(results),
        "wall_time_s": round(wall_s, 3),
        "avg_page_s": round(wall_s / max(1, len(results)), 3),
        "total_chars": total_chars,
        "total_words": total_words,
        "total_figures": total_figs,
        "flagged_pages": flagged,
        "retried_pages": retried,
        "failed_pages": failed,
    }


def _thumb_to_data_uri(thumb_path: Path) -> str:
    if not thumb_path.exists():
        return ""
    b64 = base64.b64encode(thumb_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _render_compare_html(
    pdf_name: str,
    summary: dict[str, Any],
    thumbs_dir: Path,
    results_a: list[PageOCRResult],
    results_b: list[PageOCRResult],
) -> str:
    name_a = summary["backends"][0]["backend"]
    name_b = summary["backends"][1]["backend"]
    sa = summary["backends"][0]
    sb = summary["backends"][1]

    rows: list[str] = []
    for ra, rb in zip(results_a, results_b, strict=False):
        uri = _thumb_to_data_uri(thumbs_dir / f"page_{ra.page_index:04d}.jpg")
        img_tag = f'<img src="{uri}" alt="Page {ra.page_index}"/>' if uri else "<em>No preview</em>"
        flag_a = " &middot; FLAGGED" if ra.qa.is_flagged else ""
        flag_b = " &middot; FLAGGED" if rb.qa.is_flagged else ""
        rows.append(
            f"""<section class="page-row">
  <header>
    <strong>Page {ra.page_index}</strong> (PDF p.{ra.source_pdf_page}{f" {ra.spread_side}" if ra.spread_side else ""})
  </header>
  <div class="grid">
    <div class="col scan">{img_tag}</div>
    <div class="col">
      <div class="col-meta">{html.escape(name_a)} &middot; {ra.latency_s:.2f}s &middot; {len(ra.markdown)} chars &middot; {len(ra.figures)} figs{flag_a}</div>
      <pre>{html.escape(ra.markdown)}</pre>
    </div>
    <div class="col">
      <div class="col-meta">{html.escape(name_b)} &middot; {rb.latency_s:.2f}s &middot; {len(rb.markdown)} chars &middot; {len(rb.figures)} figs{flag_b}</div>
      <pre>{html.escape(rb.markdown)}</pre>
    </div>
  </div>
</section>"""
        )

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>A/B OCR Compare — {html.escape(pdf_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 1.5rem; background: #f1f5f9; color: #0f172a; }}
  table.summary {{ border-collapse: collapse; background: #fff; margin-bottom: 1.5rem; width: 100%; max-width: 900px; }}
  table.summary th, table.summary td {{ border: 1px solid #cbd5e1; padding: 0.5rem 0.75rem; text-align: left; }}
  table.summary th {{ background: #e2e8f0; }}
  .page-row {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; margin-bottom: 1.5rem; overflow: hidden; }}
  .page-row header {{ padding: 0.65rem 1rem; background: #f8fafc; border-bottom: 1px solid #e2e8f0; }}
  .grid {{ display: grid; grid-template-columns: 0.9fr 1fr 1fr; }}
  .col {{ padding: 0.85rem; border-right: 1px solid #e2e8f0; overflow-x: auto; }}
  .col:last-child {{ border-right: none; }}
  .col.scan {{ background: #f8fafc; text-align: center; }}
  .col.scan img {{ max-width: 100%; height: auto; border: 1px solid #cbd5e1; }}
  .col-meta {{ font-size: 0.8rem; color: #475569; margin-bottom: 0.5rem; font-weight: 600; }}
  pre {{ white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84rem; line-height: 1.45; margin: 0; }}
  @media (max-width: 1100px) {{ .grid {{ grid-template-columns: 1fr; }} .col {{ border-right: none; border-bottom: 1px solid #e2e8f0; }} }}
</style>
</head>
<body>
  <h1>A/B OCR Comparison: {html.escape(pdf_name)}</h1>
  <table class="summary">
    <tr><th>Metric</th><th>{html.escape(name_a)}</th><th>{html.escape(name_b)}</th></tr>
    <tr><td>Pages</td><td>{sa["pages"]}</td><td>{sb["pages"]}</td></tr>
    <tr><td>Total / Avg Time</td><td>{sa["wall_time_s"]}s ({sa["avg_page_s"]}s/p)</td><td>{sb["wall_time_s"]}s ({sb["avg_page_s"]}s/p)</td></tr>
    <tr><td>Total Chars / Words</td><td>{sa["total_chars"]} / {sa["total_words"]}</td><td>{sb["total_chars"]} / {sb["total_words"]}</td></tr>
    <tr><td>Figures Extracted</td><td>{sa["total_figures"]}</td><td>{sb["total_figures"]}</td></tr>
    <tr><td>Flagged / Retried / Failed</td><td>{len(sa["flagged_pages"])} / {len(sa["retried_pages"])} / {len(sa["failed_pages"])}</td><td>{len(sb["flagged_pages"])} / {len(sb["retried_pages"])} / {len(sb["failed_pages"])}</td></tr>
  </table>
  {"".join(rows)}
</body>
</html>
"""


def run_ab_compare(
    pdf_path: Path,
    output_dir: Path,
    pages_spec: str = "1-10",
    config: PipelineConfig | None = None,
    backends: tuple[OCRBackend, OCRBackend] | None = None,
    gpu_profile: GpuProfile | None = None,
) -> Path:
    """Run Qwen3-VL and Chandra OCR 2 sequentially on sample pages and write compare_report.html."""
    cfg = config or PipelineConfig()
    profile = gpu_profile or detect_gpu_profile()
    out_dir = Path(output_dir)
    thumbs_dir = out_dir / "thumbnails"
    out_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    total_pages = get_pdf_page_count(pdf_path)
    selected_pages = parse_page_range(pages_spec, total_pages)

    preprocessed: list[PreprocessedPage] = []
    logical_idx = 1
    for src_page, raw_img, embedded in iter_pdf_pages(
        pdf_path,
        dpi=cfg.preprocess.dpi,
        pages=selected_pages,
        extract_embedded_text=False,
    ):
        parts = preprocess_page(
            raw_img,
            source_pdf_page=src_page,
            start_logical_index=logical_idx,
            config=cfg.preprocess,
            embedded_text=embedded,
        )
        for p in parts:
            thumb = make_thumbnail(p.display_image, max_px=650)
            buf = BytesIO()
            thumb.save(buf, format="JPEG", quality=80, optimize=True)
            atomic_write_bytes(thumbs_dir / f"page_{p.page_index:04d}.jpg", buf.getvalue())
        preprocessed.extend(parts)
        logical_idx += len(parts)

    if backends is not None:
        backend_a, backend_b = backends
    else:
        backend_a = create_backend("qwen3-vl", cfg, gpu_profile=profile)
        backend_b = create_backend("chandra", cfg, gpu_profile=profile)

    all_results: list[list[PageOCRResult]] = []
    summaries: list[dict[str, Any]] = []

    for backend in (backend_a, backend_b):
        figs_dir = out_dir / f"figures_{backend.name}"
        figs_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        backend.load()
        try:
            res = backend.ocr_batch(preprocessed, figs_dir)
        finally:
            backend.unload()
        wall_s = time.perf_counter() - t0
        all_results.append(res)
        summaries.append(_summarize_backend(backend.name, res, wall_s))

    summary_payload = {
        "source_pdf": str(pdf_path),
        "pages_spec": pages_spec,
        "backends": summaries,
    }
    atomic_write_text(
        out_dir / "compare_summary.json",
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
    )

    report_path = out_dir / "compare_report.html"
    atomic_write_text(
        report_path,
        _render_compare_html(
            pdf_path.name,
            summary_payload,
            thumbs_dir,
            all_results[0],
            all_results[1],
        ),
    )
    return report_path
