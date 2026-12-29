"""Typer CLI for pdf2epub."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import typer
from rich.console import Console

from pdf2epub.compare import run_ab_compare
from pdf2epub.config import (
    EpubConfig,
    OCRConfig,
    PipelineConfig,
    PreprocessConfig,
    detect_gpu_profile,
)
from pdf2epub.pipeline import run_build_epub, run_convert, run_ocr

app = typer.Typer(
    name="pdf2epub",
    help="Convert Latin-script Turkish book PDFs into EPUB 3 using open-weights AI OCR.",
    add_completion=False,
)
console = Console()


@app.command()
def ocr(
    input_path: Path = typer.Argument(..., help="PDF file or directory containing PDFs"),
    work_dir: Path = typer.Option(..., "--work-dir", "-w", help="Resumable Drive workspace directory"),
    backend: Literal["qwen3-vl", "chandra"] = typer.Option("qwen3-vl", "--backend", "-b", help="OCR backend"),
    pages: str | None = typer.Option(None, "--pages", "-p", help="Optional 1-based page range, e.g. '1-15,20'"),
    dpi: int = typer.Option(250, "--dpi", help="PDF rendering DPI"),
    no_split_spreads: bool = typer.Option(False, "--no-split-spreads", help="Disable auto 2-page spread splitting"),
    no_deskew: bool = typer.Option(False, "--no-deskew", help="Disable auto-deskew"),
    prefer_embedded_text: bool = typer.Option(
        False, "--prefer-embedded-text", help="Reuse clean embedded PDF text layer when available"
    ),
    batch_size: int = typer.Option(8, "--batch-size", help="Pages per vLLM batch / checkpoint flush"),
    model_id: str | None = typer.Option(None, "--model-id", help="Override Hugging Face model ID"),
) -> None:
    """Stage 1: Run resumable GPU OCR and save per-page checkpoints to Drive."""
    profile = detect_gpu_profile()
    console.print(f"GPU profile: [cyan]{profile.name}[/cyan] ({profile.vram_gb:.1f} GB VRAM)")

    cfg = PipelineConfig(
        preprocess=PreprocessConfig(
            dpi=dpi,
            auto_split_spreads=not no_split_spreads,
            auto_deskew=not no_deskew,
            prefer_embedded_text=prefer_embedded_text,
        ),
        ocr=OCRConfig(
            backend=backend,
            model_id=model_id,
            batch_size=batch_size,
        ),
    )
    workspaces, errors = run_ocr(
        input_path=input_path,
        work_dir=work_dir,
        config=cfg,
        pages_spec=pages,
        gpu_profile=profile,
    )
    console.print(f"Completed {len(workspaces)} book(s), {len(errors)} error(s).")
    if errors and not workspaces:
        raise typer.Exit(code=1)


@app.command("build-epub")
def build_epub_cmd(
    work_dir: Path = typer.Argument(..., help="Book workspace directory or parent folder of workspaces"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Directory for output .epub files"),
    title: str | None = typer.Option(None, "--title", help="Override book title"),
    author: str | None = typer.Option(None, "--author", help="Override book author"),
    cover: Path | None = typer.Option(None, "--cover", help="Override cover image path"),
    fetch_metadata: bool = typer.Option(
        False, "--fetch-metadata", help="Look up book metadata and cover on Kobo, Amazon, and Goodreads"
    ),
    no_strip_headers: bool = typer.Option(
        False, "--no-strip-headers", help="Keep running headers/footers/page numbers"
    ),
    no_footnotes: bool = typer.Option(
        False, "--no-footnotes", help="Disable EPUB 3 interactive footnote linking"
    ),
) -> None:
    """Stage 2: Fast CPU-only EPUB 3 assembly from editable page Markdown checkpoints."""
    cfg = PipelineConfig(
        epub=EpubConfig(
            title=title,
            author=author,
            cover_path=str(cover) if cover else None,
            fetch_metadata=fetch_metadata,
            strip_headers_footers=not no_strip_headers,
            link_footnotes=not no_footnotes,
        )
    )
    epubs = run_build_epub(work_dir=work_dir, output_dir=output_dir, config=cfg)
    console.print(f"Generated {len(epubs)} EPUB file(s).")


@app.command()
def convert(
    input_path: Path = typer.Argument(..., help="PDF file or directory containing PDFs"),
    work_dir: Path = typer.Option(..., "--work-dir", "-w", help="Resumable Drive workspace directory"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Directory for output .epub files"),
    backend: Literal["qwen3-vl", "chandra"] = typer.Option("qwen3-vl", "--backend", "-b", help="OCR backend"),
    pages: str | None = typer.Option(None, "--pages", "-p", help="Optional 1-based page range"),
    dpi: int = typer.Option(250, "--dpi", help="PDF rendering DPI"),
    no_split_spreads: bool = typer.Option(False, "--no-split-spreads", help="Disable auto 2-page spread splitting"),
    no_deskew: bool = typer.Option(False, "--no-deskew", help="Disable auto-deskew"),
    prefer_embedded_text: bool = typer.Option(
        False, "--prefer-embedded-text", help="Reuse clean embedded PDF text layer when available"
    ),
    batch_size: int = typer.Option(8, "--batch-size", help="Pages per vLLM batch"),
    model_id: str | None = typer.Option(None, "--model-id", help="Override Hugging Face model ID"),
    title: str | None = typer.Option(None, "--title", help="Override book title"),
    author: str | None = typer.Option(None, "--author", help="Override book author"),
    cover: Path | None = typer.Option(None, "--cover", help="Override cover image path"),
    fetch_metadata: bool = typer.Option(
        False, "--fetch-metadata", help="Look up book metadata and cover on Kobo, Amazon, and Goodreads"
    ),
    no_strip_headers: bool = typer.Option(False, "--no-strip-headers", help="Keep running headers/footers"),
    no_footnotes: bool = typer.Option(False, "--no-footnotes", help="Disable EPUB 3 footnote linking"),
) -> None:
    """Run Stage 1 (OCR) followed by Stage 2 (EPUB 3 assembly)."""
    cfg = PipelineConfig(
        preprocess=PreprocessConfig(
            dpi=dpi,
            auto_split_spreads=not no_split_spreads,
            auto_deskew=not no_deskew,
            prefer_embedded_text=prefer_embedded_text,
        ),
        ocr=OCRConfig(
            backend=backend,
            model_id=model_id,
            batch_size=batch_size,
        ),
        epub=EpubConfig(
            title=title,
            author=author,
            cover_path=str(cover) if cover else None,
            fetch_metadata=fetch_metadata,
            strip_headers_footers=not no_strip_headers,
            link_footnotes=not no_footnotes,
        ),
    )
    epubs, errors = run_convert(
        input_path=input_path,
        work_dir=work_dir,
        output_dir=output_dir,
        config=cfg,
        pages_spec=pages,
    )
    console.print(f"Converted {len(epubs)} EPUB(s), {len(errors)} error(s).")
    if errors and not epubs:
        raise typer.Exit(code=1)


@app.command()
def compare(
    pdf_path: Path = typer.Argument(..., help="Sample Turkish book PDF to compare"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Directory for compare_report.html"),
    pages: str = typer.Option("1-10", "--pages", "-p", help="Sample page range, e.g. '1-15'"),
    dpi: int = typer.Option(250, "--dpi", help="PDF rendering DPI"),
    no_split_spreads: bool = typer.Option(False, "--no-split-spreads", help="Disable auto 2-page spread splitting"),
) -> None:
    """A/B compare Qwen3-VL-8B vs Chandra OCR 2 on sample pages."""
    cfg = PipelineConfig(
        preprocess=PreprocessConfig(
            dpi=dpi,
            auto_split_spreads=not no_split_spreads,
        )
    )
    report_path = run_ab_compare(
        pdf_path=pdf_path,
        output_dir=output_dir,
        pages_spec=pages,
        config=cfg,
    )
    console.print(f"[green]Comparison report written to:[/green] {report_path}")


if __name__ == "__main__":
    app()
