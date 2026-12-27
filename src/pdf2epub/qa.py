"""QA report generation and standalone side-by-side HTML review page for flagged pages."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

from pdf2epub.models import PageOCRResult
from pdf2epub.workspace import BookWorkspace, atomic_write_text


def _image_file_to_data_uri(path: Path) -> str | None:
    if not path.exists():
        return None
    ext = path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _page_flag_badges(page: PageOCRResult) -> list[str]:
    badges: list[str] = []
    if page.qa.error:
        badges.append(f"error: {page.qa.error}")
    if page.qa.retried:
        badges.append(f"retried x{page.qa.retry_count}")
    if page.qa.low_density:
        badges.append("low density")
    if page.qa.unplaced_figures > 0:
        badges.append(f"unplaced figures: {page.qa.unplaced_figures}")
    if page.qa.unmatched_footnotes:
        badges.append(f"unmatched footnotes: {', '.join(page.qa.unmatched_footnotes)}")
    return badges


def _render_review_html(
    book_title: str, flagged_pages: list[PageOCRResult], workspace: BookWorkspace
) -> str:
    title_esc = html.escape(book_title)
    if not flagged_pages:
        return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>QA Review — {title_esc}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; background: #f8fafc; color: #0f172a; }}
  .ok-card {{ background: #ecfdf5; border: 1px solid #10b981; border-radius: 10px; padding: 1.5rem; max-width: 720px; }}
</style>
</head>
<body>
  <div class="ok-card">
    <h1>{title_esc}</h1>
    <p>All pages passed QA with no flags.</p>
  </div>
</body>
</html>
"""

    cards: list[str] = []
    for p in flagged_pages:
        badges = _page_flag_badges(p)
        badge_html = " ".join(
            f'<span class="badge">{html.escape(b)}</span>' for b in badges
        )
        thumb_uri = _image_file_to_data_uri(workspace.thumbnail_path(p.page_index))
        img_html = (
            f'<img src="{thumb_uri}" alt="Page {p.page_index} scan"/>'
            if thumb_uri
            else '<div class="no-img">No thumbnail available</div>'
        )
        md_file = f"pages/page_{p.page_index:04d}.md"
        spread_note = f" (PDF p.{p.source_pdf_page} {p.spread_side})" if p.spread_side else f" (PDF p.{p.source_pdf_page})"
        cards.append(
            f"""<section class="card">
  <header>
    <div>
      <strong>Page {p.page_index}</strong><span class="meta">{html.escape(spread_note)} &middot; backend: {html.escape(p.backend)} &middot; edit: <code>{html.escape(md_file)}</code></span>
    </div>
    <div class="badges">{badge_html}</div>
  </header>
  <div class="grid">
    <div class="col scan">{img_html}</div>
    <div class="col ocr"><pre>{html.escape(p.markdown)}</pre></div>
  </div>
</section>"""
        )

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>QA Review (Flagged Pages) — {title_esc}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 1.5rem; background: #f1f5f9; color: #0f172a; }}
  h1 {{ margin-bottom: 0.25rem; }}
  .subtitle {{ color: #475569; margin-bottom: 1.5rem; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; margin-bottom: 1.5rem; overflow: hidden; box-shadow: 0 1px 2px rgba(0,0,0,0.05); }}
  .card header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem; padding: 0.75rem 1rem; background: #f8fafc; border-bottom: 1px solid #e2e8f0; }}
  .meta {{ color: #64748b; font-size: 0.9rem; margin-left: 0.5rem; }}
  .badge {{ display: inline-block; background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; border-radius: 999px; padding: 0.15rem 0.6rem; font-size: 0.8rem; font-weight: 600; margin-left: 0.25rem; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0; }}
  .col {{ padding: 1rem; overflow-x: auto; }}
  .col.scan {{ border-right: 1px solid #e2e8f0; background: #f8fafc; text-align: center; }}
  .col.scan img {{ max-width: 100%; height: auto; border: 1px solid #cbd5e1; }}
  .col.ocr pre {{ white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.88rem; line-height: 1.5; margin: 0; }}
  .no-img {{ color: #64748b; padding: 2rem; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} .col.scan {{ border-right: none; border-bottom: 1px solid #e2e8f0; }} }}
</style>
</head>
<body>
  <h1>QA Review: {title_esc}</h1>
  <p class="subtitle">Showing <strong>{len(flagged_pages)}</strong> flagged page(s) only. Edit the corresponding Markdown file on Drive and re-run <code>pdf2epub build-epub</code>.</p>
  {"".join(cards)}
</body>
</html>
"""


def generate_qa_reports(
    workspace: BookWorkspace,
    pages: list[PageOCRResult],
    unmatched_footnotes: dict[int, list[str]] | None = None,
) -> dict[str, Any]:
    """Generate qa_report.json, qa_report.md, and flagged-only review.html."""
    unmatched = unmatched_footnotes or {}
    manifest = workspace.load_manifest()
    book_title = manifest.metadata.title if manifest else workspace.root_dir.name

    # Merge unmatched footnote flags into in-memory copies
    enriched_pages: list[PageOCRResult] = []
    for p in pages:
        copy = p.model_copy(deep=True)
        if p.page_index in unmatched:
            copy.qa.unmatched_footnotes = sorted(
                set(copy.qa.unmatched_footnotes + unmatched[p.page_index])
            )
        enriched_pages.append(copy)

    retried = [p.page_index for p in enriched_pages if p.qa.retried]
    failed = [p.page_index for p in enriched_pages if p.status == "failed" or p.qa.error]
    low_density = [p.page_index for p in enriched_pages if p.qa.low_density]
    blank = [p.page_index for p in enriched_pages if p.qa.blank]
    split_spreads = [p.page_index for p in enriched_pages if p.qa.auto_split_spread]
    unplaced_figs = [p.page_index for p in enriched_pages if p.qa.unplaced_figures > 0]
    fn_issues = [p.page_index for p in enriched_pages if p.qa.unmatched_footnotes]
    flagged = [p for p in enriched_pages if p.qa.is_flagged]

    report: dict[str, Any] = {
        "book_title": book_title,
        "total_logical_pages": len(enriched_pages),
        "flagged_count": len(flagged),
        "flagged_pages": [p.page_index for p in flagged],
        "retried_pages": retried,
        "failed_pages": failed,
        "low_density_pages": low_density,
        "blank_pages": blank,
        "auto_split_spread_pages": split_spreads,
        "unplaced_figure_pages": unplaced_figs,
        "unmatched_footnote_pages": fn_issues,
        "total_figures": sum(len(p.figures) for p in enriched_pages),
    }

    atomic_write_text(
        workspace.qa_json_path,
        json.dumps(report, indent=2, ensure_ascii=False),
    )

    md_lines = [
        f"# QA Report: {book_title}",
        "",
        f"- **Total logical pages:** {len(enriched_pages)}",
        f"- **Flagged pages:** {len(flagged)}",
        f"- **Auto-split spread pages:** {len(split_spreads)}",
        f"- **Blank pages:** {len(blank)}",
        f"- **Total figures extracted:** {report['total_figures']}",
        f"- **Retried pages:** {retried or 'none'}",
        f"- **Failed pages:** {failed or 'none'}",
        f"- **Low-density pages:** {low_density or 'none'}",
        f"- **Pages with unplaced figures (appended):** {unplaced_figs or 'none'}",
        f"- **Pages with unmatched footnotes:** {fn_issues or 'none'}",
        "",
    ]
    if flagged:
        md_lines.append("## Flagged Pages to Inspect")
        md_lines.append("")
        md_lines.append("Open `review.html` for a side-by-side comparison, then edit:")
        md_lines.append("")
        for p in flagged:
            badges = ", ".join(_page_flag_badges(p))
            md_lines.append(
                f"- `pages/page_{p.page_index:04d}.md` (PDF p.{p.source_pdf_page}) — {badges}"
            )
    else:
        md_lines.append("All pages passed QA with no flags.")

    atomic_write_text(workspace.qa_md_path, "\n".join(md_lines) + "\n")
    atomic_write_text(
        workspace.review_html_path,
        _render_review_html(book_title, flagged, workspace),
    )
    return report
