"""Turkish chapter splitting, footnote renumbering, metadata inference, and XHTML rendering."""

from __future__ import annotations

import html
import re
from pathlib import Path

from markdown_it import MarkdownIt

from pdf2epub.config import EpubConfig
from pdf2epub.models import BookManifest, BookMetadata, Chapter, PageOCRResult
from pdf2epub.turkish import (
    dehyphenate_turkish,
    normalize_turkish_text,
    strip_running_headers_footers,
    tr_lower,
    tr_title,
)
from pdf2epub.workspace import slugify_name

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
_FN_DEF_RE = re.compile(r"^\[\^([^\]\s]+)\]:\s*(.+)$")
_FN_REF_RE = re.compile(r"\[\^([^\]\s]+)\](?!:)")

_TURKISH_DIVISION_KEYWORDS = (
    "bölüm",
    "kısım",
    "önsöz",
    "ön söz",
    "giriş",
    "sunuş",
    "sonuç",
    "sonsöz",
    "ekler",
    "kaynakça",
    "bibliyografya",
    "dizin",
    "notlar",
    "içindekiler",
    "ithaf",
)

_NUMBERED_CHAPTER_RE = re.compile(
    r"^(?:(?:birinci|ikinci|üçüncü|dördüncü|beşinci|altıncı|yedinci|sekizinci|dokuzuncu|onuncu)\s+bölüm|"
    r"(?:bölüm|kısım)\s+[ivxlcdm\d]+|"
    r"[ivxlcdm]{1,5}\.\s+\S+|"
    r"\d{1,3}\.\s+\S+)$",
    re.IGNORECASE,
)

_MD_RENDERER = MarkdownIt("commonmark", {"html": False, "typographer": False}).enable(
    ["table"]
)


def _format_heading_title(raw_title: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw_title).strip()
    alpha_chars = [c for c in cleaned if c.isalpha()]
    if alpha_chars and all(c.isupper() for c in alpha_chars) and len(alpha_chars) >= 4:
        return tr_title(cleaned)
    return cleaned


def is_chapter_heading(line: str) -> str | None:
    """Return normalized chapter title if line is a chapter boundary, else None."""
    stripped = line.strip()
    if not stripped:
        return None

    m = _HEADING_RE.match(stripped)
    if m:
        level = len(m.group(1))
        title = m.group(2).strip()
        # Treat # and ## headings as chapter boundaries
        if level <= 2 and title:
            return _format_heading_title(title)
        return None

    # Standalone plain-text Turkish chapter titles (short single line)
    if len(stripped) <= 72 and not stripped.endswith((".", ",", ";", "!", "?")):
        low = tr_lower(stripped)
        if low in _TURKISH_DIVISION_KEYWORDS or _NUMBERED_CHAPTER_RE.match(low):
            return _format_heading_title(stripped)

    return None


def infer_book_metadata(
    manifest: BookManifest,
    pages: list[PageOCRResult],
    config: EpubConfig,
    pdf_meta: dict[str, str] | None = None,
) -> BookMetadata:
    """Resolve title, author, language, and cover candidate using priority order."""
    pdf_meta = pdf_meta or {}
    fallback_title = manifest.book_slug.replace("-", " ").title()

    title = (
        (config.title or "").strip()
        or (manifest.metadata.title if manifest.metadata.title != fallback_title else "")
        or (pdf_meta.get("title") or "").strip()
    )
    if not title:
        # Front-matter heuristic: first # heading on pages 1-3
        for p in pages[:3]:
            for ln in p.markdown.splitlines():
                m = _HEADING_RE.match(ln.strip())
                if m and len(m.group(1)) == 1:
                    candidate = _format_heading_title(m.group(2))
                    if len(candidate) >= 2:
                        title = candidate
                        break
            if title:
                break
    if not title:
        title = manifest.metadata.title or fallback_title

    author = (
        (config.author or "").strip()
        or (
            manifest.metadata.author
            if manifest.metadata.author not in ("", "Bilinmiyor")
            else ""
        )
        or (pdf_meta.get("author") or "").strip()
        or "Bilinmiyor"
    )

    cover_filename = manifest.metadata.cover_filename
    if config.auto_detect_cover and not config.cover_path and not cover_filename and pages:
        first = pages[0]
        if first.is_cover_candidate and first.figures:
            cover_filename = first.figures[0].filename

    return BookMetadata(
        title=title,
        author=author,
        language=config.language or manifest.metadata.language or "tr",
        identifier=manifest.metadata.identifier,
        cover_filename=cover_filename,
    )


def _split_pages_into_chapter_chunks(
    pages: list[tuple[int, str]],
) -> list[tuple[str, list[tuple[int, str]]]]:
    """Group logical pages into (chapter_title, [(page_index, md_fragment), ...])."""
    chapters: list[tuple[str, list[tuple[int, str]]]] = []
    cur_title = "Başlangıç"
    cur_parts: list[tuple[int, str]] = []
    has_seen_heading = False

    for page_idx, md in pages:
        if not md.strip():
            continue
        lines = md.splitlines()
        buffer: list[str] = []

        for ln in lines:
            heading = is_chapter_heading(ln)
            if heading is not None:
                text = "\n".join(buffer).strip()
                if text:
                    cur_parts.append((page_idx, text))
                buffer.clear()
                if cur_parts and (has_seen_heading or _has_meaningful_prose(cur_parts)):
                    chapters.append((cur_title, cur_parts))
                    cur_parts = []
                elif cur_parts and not has_seen_heading:
                    # Short front-matter before first real chapter -> keep as "Başlangıç"
                    chapters.append((cur_title, cur_parts))
                    cur_parts = []
                cur_title = heading
                has_seen_heading = True
                # Include heading as H1 in the new chapter
                buffer.append(f"# {heading}")
            else:
                buffer.append(ln)
        text = "\n".join(buffer).strip()
        if text:
            cur_parts.append((page_idx, text))
        buffer.clear()

    if cur_parts:
        chapters.append((cur_title, cur_parts))

    return chapters


def _has_meaningful_prose(parts: list[tuple[int, str]]) -> bool:
    total = sum(len(text.strip()) for _, text in parts)
    return total > 20


def process_chapter_footnotes(
    page_fragments: list[tuple[int, str]],
    chapter_index: int,
) -> tuple[str, list[tuple[str, str]], dict[int, list[str]]]:
    """Renumber footnotes sequentially per chapter and detect unmatched refs/defs.

    Matches references within each page first (handles print books where every
    page restarts footnote numbering at 1), then falls back to chapter-wide matching.
    """
    unmatched_by_page: dict[int, list[str]] = {}
    chapter_footnotes: list[tuple[str, str]] = []
    next_num = 1

    # Track body fragments and per-page definitions
    processed_pages: list[tuple[int, str]] = []

    for page_idx, fragment in page_fragments:
        lines = fragment.splitlines()
        body_lines: list[str] = []
        defs: dict[str, str] = {}
        current_def_key: str | None = None

        for ln in lines:
            m_def = _FN_DEF_RE.match(ln.strip())
            if m_def:
                current_def_key = m_def.group(1)
                defs[current_def_key] = m_def.group(2).strip()
            elif current_def_key is not None and ln.strip() and not ln.strip().startswith("#"):
                # Continuation line of multi-line footnote definition
                defs[current_def_key] = f"{defs[current_def_key]} {ln.strip()}"
            else:
                current_def_key = None
                body_lines.append(ln)

        body_text = "\n".join(body_lines).strip()
        page_key_map: dict[str, str] = {}
        used_def_keys: set[str] = set()

        def replace_ref(match: re.Match[str], _defs: dict[str, str] = defs, _map: dict[str, str] = page_key_map, _used: set[str] = used_def_keys, _pidx: int = page_idx) -> str:
            nonlocal next_num
            orig_key = match.group(1)
            if orig_key in _map:
                new_id = _map[orig_key]
                return f"[[FNREF:{new_id}]]"
            if orig_key in _defs:
                new_id = f"{chapter_index}-{next_num}"
                next_num += 1
                _map[orig_key] = new_id
                _used.add(orig_key)
                chapter_footnotes.append((new_id, _defs[orig_key]))
                return f"[[FNREF:{new_id}]]"
            unmatched_by_page.setdefault(_pidx, []).append(f"ref:[^{orig_key}]")
            return match.group(0)

        body_rewritten = _FN_REF_RE.sub(replace_ref, body_text)

        for dk in defs:
            if dk not in used_def_keys:
                unmatched_by_page.setdefault(page_idx, []).append(f"def:[^{dk}]")

        if body_rewritten:
            processed_pages.append((page_idx, body_rewritten))

    # Stitch prose across page boundaries within the chapter
    stitched_parts: list[str] = []
    for _pidx, text in processed_pages:
        norm = dehyphenate_turkish(normalize_turkish_text(text))
        blocks = [b.strip() for b in re.split(r"\n{2,}", norm) if b.strip()]
        for b_idx, block in enumerate(blocks):
            if (
                b_idx == 0
                and stitched_parts
                and not stitched_parts[-1].rstrip().endswith(
                    (".", "!", "?", ":", "…", '"', "»", "”", ")")
                )
                and not stitched_parts[-1].lstrip().startswith(("#", "![", "-", "*", ">"))
                and not block.lstrip().startswith(("#", "![", "-", "*", ">", "|", "—"))
            ):
                prev = stitched_parts[-1].rstrip()
                if prev.endswith("-") and not prev.endswith("--") and block and block[0].islower():
                    stitched_parts[-1] = prev[:-1] + block
                else:
                    stitched_parts[-1] = f"{prev} {block}"
            else:
                stitched_parts.append(block)

    combined_md = "\n\n".join(stitched_parts).strip()
    return combined_md, chapter_footnotes, unmatched_by_page


def _render_chapter_html(
    markdown: str,
    footnotes: list[tuple[str, str]],
    link_footnotes: bool,
) -> tuple[str, list[str]]:
    """Render chapter Markdown to clean semantic EPUB 3 XHTML body fragment."""
    figure_filenames: list[str] = []
    processed_blocks: list[str] = []

    for block in re.split(r"\n{2,}", markdown.strip()):
        b = block.strip()
        if not b:
            continue
        m_img = _IMAGE_RE.match(b)
        if m_img:
            caption = m_img.group(1).strip()
            raw_src = m_img.group(2).strip()
            fname = Path(raw_src).name
            figure_filenames.append(fname)
            alt_esc = html.escape(caption or "Görsel", quote=True)
            cap_html = (
                f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
            )
            processed_blocks.append(
                f'<figure class="book-figure"><img src="images/{html.escape(fname, quote=True)}" alt="{alt_esc}"/>{cap_html}</figure>'
            )
        else:
            rendered = _MD_RENDERER.render(b).strip()
            processed_blocks.append(rendered)

    body_html = "\n".join(processed_blocks)

    if link_footnotes and footnotes:
        # Replace [[FNREF:ch-n]] placeholders with EPUB 3 noteref links
        display_num = {fid: str(i) for i, (fid, _) in enumerate(footnotes, start=1)}

        def ref_repl(match: re.Match[str]) -> str:
            fid = match.group(1)
            label = display_num.get(fid, fid)
            return (
                f'<a id="fnref-{fid}" href="#fn-{fid}" '
                f'epub:type="noteref" role="doc-noteref" class="fnref">'
                f"<sup>{label}</sup></a>"
            )

        body_html = re.sub(r"\[\[FNREF:([^\]]+)\]\]", ref_repl, body_html)

        aside_items: list[str] = []
        for fid, fn_text in footnotes:
            label = display_num[fid]
            fn_rendered = html.escape(fn_text)
            aside_items.append(
                f'<aside id="fn-{fid}" epub:type="footnote" role="doc-footnote" class="footnote">'
                f'<p><a href="#fnref-{fid}" class="fnback" role="doc-backlink">{label}.</a> {fn_rendered}</p>'
                f"</aside>"
            )
        body_html += (
            '\n<section class="footnotes" epub:type="footnotes" role="doc-endnotes">\n'
            + "\n".join(aside_items)
            + "\n</section>"
        )
    else:
        body_html = re.sub(r"\[\[FNREF:[^\]]+\]\]", "", body_html)

    return body_html, figure_filenames


def build_chapters(
    pages: list[PageOCRResult],
    config: EpubConfig,
) -> tuple[list[Chapter], dict[int, list[str]]]:
    """Post-process pages into structured EPUB chapters and unmatched-footnote map."""
    if not pages:
        return [], {}

    raw_mds = [normalize_turkish_text(p.markdown) for p in pages]
    if config.strip_headers_footers:
        cleaned_mds, _, _ = strip_running_headers_footers(raw_mds)
    else:
        cleaned_mds = raw_mds

    page_pairs: list[tuple[int, str]] = [
        (p.page_index, md)
        for p, md in zip(pages, cleaned_mds, strict=True)
        if not p.qa.blank and md.strip()
    ]
    if not page_pairs:
        return [], {}

    chunks = _split_pages_into_chapter_chunks(page_pairs)
    chapters: list[Chapter] = []
    all_unmatched: dict[int, list[str]] = {}

    for idx, (title, fragments) in enumerate(chunks, start=1):
        if config.link_footnotes:
            chapter_md, footnotes, unmatched = process_chapter_footnotes(fragments, idx)
            for pidx, items in unmatched.items():
                all_unmatched.setdefault(pidx, []).extend(items)
        else:
            chapter_md = "\n\n".join(t for _, t in fragments)
            footnotes = []

        if not config.stitch_paragraphs:
            chapter_md = "\n\n".join(dehyphenate_turkish(t) for _, t in fragments)
            if config.link_footnotes:
                chapter_md, footnotes, _ = process_chapter_footnotes(fragments, idx)

        html_body, fig_files = _render_chapter_html(
            chapter_md, footnotes, link_footnotes=config.link_footnotes
        )
        chapters.append(
            Chapter(
                index=idx,
                title=title,
                slug=slugify_name(title)[:40],
                html_body=html_body,
                footnotes=footnotes,
                figure_filenames=fig_files,
            )
        )

    return chapters, all_unmatched
