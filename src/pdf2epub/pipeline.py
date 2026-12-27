"""Two-stage pipeline orchestration (resumable GPU OCR + fast CPU EPUB build)."""

from __future__ import annotations

import logging
from pathlib import Path

from rich.console import Console

from pdf2epub.config import GpuProfile, PipelineConfig, detect_gpu_profile
from pdf2epub.epub_builder import build_epub
from pdf2epub.models import PageOCRResult, PageQAFlags
from pdf2epub.ocr import OCRBackend, create_backend
from pdf2epub.pdf_loader import (
    extract_pdf_metadata,
    get_pdf_page_count,
    is_embedded_text_usable,
    iter_pdf_pages,
    parse_page_range,
)
from pdf2epub.preprocess import PreprocessedPage, preprocess_page
from pdf2epub.qa import generate_qa_reports
from pdf2epub.workspace import BookWorkspace, slugify_name

logger = logging.getLogger("pdf2epub")
console = Console()


def discover_pdfs(input_path: Path) -> list[Path]:
    """Return a single PDF or sorted list of *.pdf files inside a directory."""
    p = Path(input_path)
    if p.is_file():
        if p.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {p}")
        return [p]
    if p.is_dir():
        pdfs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".pdf")
        if not pdfs:
            raise FileNotFoundError(f"No PDF files found in directory: {p}")
        return pdfs
    raise FileNotFoundError(f"Input path does not exist: {p}")


def _next_logical_index(workspace: BookWorkspace) -> int:
    pages = workspace.load_all_pages()
    if not pages:
        return 1
    return max(p.page_index for p in pages) + 1


def _ocr_single_book(
    pdf_path: Path,
    workspace: BookWorkspace,
    config: PipelineConfig,
    backend: OCRBackend,
    pages_spec: str | None = None,
) -> BookWorkspace:
    total_src_pages = get_pdf_page_count(pdf_path)
    selected_pages = parse_page_range(pages_spec, total_src_pages)
    pdf_meta = extract_pdf_metadata(pdf_path)
    book_slug = slugify_name(pdf_path.stem)

    title = config.epub.title or pdf_meta.get("title") or pdf_path.stem.replace("_", " ").replace("-", " ")
    author = config.epub.author or pdf_meta.get("author") or "Bilinmiyor"

    manifest = workspace.load_or_init_manifest(
        book_slug=book_slug,
        source_pdf=str(pdf_path),
        total_source_pages=total_src_pages,
        backend=backend.name,
        title=title,
        author=author,
        language=config.epub.language,
    )

    already_done = workspace.completed_source_pages()
    remaining_src_pages = [p for p in selected_pages if p not in already_done]

    if not remaining_src_pages:
        console.print(f"[green]Already complete:[/green] {pdf_path.name} ({len(already_done)} source pages)")
        all_pages = workspace.load_all_pages()
        generate_qa_reports(workspace, all_pages)
        return workspace

    console.print(
        f"[bold]OCR:[/bold] {pdf_path.name} — {len(remaining_src_pages)} page(s) to process "
        f"({len(already_done)} cached), backend=[cyan]{backend.name}[/cyan]"
    )

    logical_idx = _next_logical_index(workspace)
    batch_items: list[PreprocessedPage] = []

    def flush_batch() -> None:
        nonlocal batch_items
        if not batch_items:
            return
        to_ocr: list[PreprocessedPage] = []
        embedded_results: list[tuple[PreprocessedPage, PageOCRResult]] = []

        for pp in batch_items:
            if (
                config.preprocess.prefer_embedded_text
                and pp.embedded_text
                and is_embedded_text_usable(pp.embedded_text)
            ):
                embedded_results.append(
                    (
                        pp,
                        PageOCRResult(
                            page_index=pp.page_index,
                            source_pdf_page=pp.source_pdf_page,
                            spread_side=pp.spread_side,
                            backend="embedded-text",
                            status="embedded",
                            markdown=pp.embedded_text.strip(),
                            raw_output=pp.embedded_text,
                            qa=PageQAFlags(
                                auto_split_spread=pp.spread_side is not None,
                                spread_side=pp.spread_side,
                                deskew_angle=pp.deskew_angle,
                            ),
                        ),
                    )
                )
            else:
                to_ocr.append(pp)

        for pp, res in embedded_results:
            workspace.save_page_result(res, thumbnail_source=pp.display_image)

        if to_ocr:
            try:
                ocr_results = backend.ocr_batch(to_ocr, workspace.figures_dir)
                for pp, res in zip(to_ocr, ocr_results, strict=True):
                    workspace.save_page_result(res, thumbnail_source=pp.display_image)
            except Exception as exc:
                # Isolate batch failure by falling back to per-page execution so one bad page won't stop the book
                logger.warning("Batch OCR error on %s (%s); retrying per-page", pdf_path.name, exc)
                for pp in to_ocr:
                    try:
                        res = backend.ocr_batch([pp], workspace.figures_dir)[0]
                    except Exception as page_exc:
                        res = PageOCRResult(
                            page_index=pp.page_index,
                            source_pdf_page=pp.source_pdf_page,
                            spread_side=pp.spread_side,
                            backend=backend.name,
                            status="failed",
                            markdown="",
                            raw_output="",
                            qa=PageQAFlags(
                                auto_split_spread=pp.spread_side is not None,
                                spread_side=pp.spread_side,
                                deskew_angle=pp.deskew_angle,
                                error=str(page_exc),
                            ),
                        )
                    workspace.save_page_result(res, thumbnail_source=pp.display_image)

        all_saved = workspace.load_all_pages()
        manifest.total_logical_pages = len(all_saved)
        manifest.completed_pages = [p.page_index for p in all_saved if p.status != "failed"]
        manifest.failed_pages = [p.page_index for p in all_saved if p.status == "failed"]
        workspace.save_manifest(manifest)
        batch_items = []

    for src_page, raw_img, embedded in iter_pdf_pages(
        pdf_path,
        dpi=config.preprocess.dpi,
        pages=remaining_src_pages,
        extract_embedded_text=config.preprocess.prefer_embedded_text,
    ):
        parts = preprocess_page(
            raw_img,
            source_pdf_page=src_page,
            start_logical_index=logical_idx,
            config=config.preprocess,
            embedded_text=embedded,
        )
        logical_idx += len(parts)
        batch_items.extend(parts)
        if len(batch_items) >= config.ocr.batch_size:
            flush_batch()

    flush_batch()

    all_pages = workspace.load_all_pages()
    generate_qa_reports(workspace, all_pages)
    console.print(
        f"[green]Finished OCR:[/green] {pdf_path.name} — "
        f"{len(manifest.completed_pages)} ok, {len(manifest.failed_pages)} failed"
    )
    return workspace


def run_ocr(
    input_path: Path,
    work_dir: Path,
    config: PipelineConfig | None = None,
    pages_spec: str | None = None,
    backend_instance: OCRBackend | None = None,
    gpu_profile: GpuProfile | None = None,
) -> tuple[list[BookWorkspace], list[tuple[Path, str]]]:
    """Run resumable Stage 1 OCR over a single PDF or folder of PDFs."""
    cfg = config or PipelineConfig()
    pdfs = discover_pdfs(input_path)
    work_root = Path(work_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    owns_backend = backend_instance is None
    backend = backend_instance or create_backend(
        cfg.ocr.backend, cfg, gpu_profile=gpu_profile or detect_gpu_profile()
    )

    workspaces: list[BookWorkspace] = []
    errors: list[tuple[Path, str]] = []

    try:
        # Only load the model if at least one book actually has uncached pages
        backend_loaded = False
        for pdf_path in pdfs:
            slug = slugify_name(pdf_path.stem)
            ws = BookWorkspace(work_root / slug)
            try:
                if not backend_loaded:
                    total_src = get_pdf_page_count(pdf_path)
                    sel = parse_page_range(pages_spec, total_src)
                    if any(p not in ws.completed_source_pages() for p in sel):
                        backend.load()
                        backend_loaded = True
                _ocr_single_book(pdf_path, ws, cfg, backend, pages_spec=pages_spec)
                workspaces.append(ws)
            except Exception as exc:
                logger.exception("Failed processing book %s: %s", pdf_path.name, exc)
                console.print(f"[red]Error processing {pdf_path.name}:[/red] {exc}")
                errors.append((pdf_path, str(exc)))
                continue
    finally:
        if owns_backend:
            backend.unload()

    return workspaces, errors


def _discover_workspaces(work_dir: Path) -> list[BookWorkspace]:
    p = Path(work_dir)
    if (p / "manifest.json").exists():
        return [BookWorkspace(p)]
    found = [
        BookWorkspace(child)
        for child in sorted(p.iterdir())
        if child.is_dir() and (child / "manifest.json").exists()
    ]
    if not found:
        raise FileNotFoundError(f"No book workspace (manifest.json) found under: {p}")
    return found


def run_build_epub(
    work_dir: Path,
    output_dir: Path,
    config: PipelineConfig | None = None,
) -> list[Path]:
    """Run fast CPU-only Stage 2 EPUB assembly for one or more workspaces."""
    cfg = config or PipelineConfig()
    workspaces = _discover_workspaces(work_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    built_paths: list[Path] = []
    for ws in workspaces:
        manifest = ws.load_manifest()
        assert manifest is not None
        out_epub = out_root / f"{manifest.book_slug}.epub"
        epub_path, unmatched = build_epub(ws, out_epub, config=cfg.epub)
        pages = ws.load_all_pages()
        generate_qa_reports(ws, pages, unmatched_footnotes=unmatched)
        console.print(f"[green]Built EPUB:[/green] {epub_path}")
        built_paths.append(epub_path)

    return built_paths


def run_convert(
    input_path: Path,
    work_dir: Path,
    output_dir: Path,
    config: PipelineConfig | None = None,
    pages_spec: str | None = None,
    backend_instance: OCRBackend | None = None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Run Stage 1 (OCR) followed by Stage 2 (EPUB build)."""
    workspaces, errors = run_ocr(
        input_path=input_path,
        work_dir=work_dir,
        config=config,
        pages_spec=pages_spec,
        backend_instance=backend_instance,
    )
    epubs: list[Path] = []
    for ws in workspaces:
        epubs.extend(run_build_epub(ws.root_dir, output_dir, config=config))
    return epubs, errors
