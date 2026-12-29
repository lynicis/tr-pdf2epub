# pdf2epub

Convert Latin-script Turkish book PDFs (modern prose, older/degraded 2-page scans, and illustrated books) into reflowable **EPUB 3** (+ EPUB 2 NCX fallback) e-books using open-weights AI OCR models on **Google Colab Pro/Pro+ (L4 / A100)**.

## Features

- **100% open-weights GPU OCR** with two pluggable v1 backends:
  - `qwen3-vl` (default): `Qwen/Qwen3-VL-8B-Instruct` (`-FP8` auto-selected on L4 24 GB, `bfloat16` on A100 40/80 GB) + `DocLayout-YOLO` for figure cropping and inline `[FIGURE_N]` placement with deterministic fallback.
  - `chandra`: `datalab-to/chandra-ocr-2` using native `data-bbox` / `data-label` layout blocks for figures, headers/footers, and footnotes.
  - In-process `vllm.LLM` batching with clean GPU teardown between models and a Hugging Face Transformers fallback.
- **Scan preprocessing** (pure NumPy + Pillow, preserving Turkish diacritic dots):
  - Auto-detect & split 2-page spreads by aspect ratio and center gutter.
  - Auto-deskew via horizontal projection variance.
  - Soft illumination flattening & contrast normalization for OCR while cropping figures from clean un-binarized images.
- **Two-stage resumable Google Drive workspace**:
  - `pdf2epub ocr`: saves atomic per-page checkpoints (`pages/page_XXXX.json`, editable `pages/page_XXXX.md`, `figures/`, `thumbnails/`, `manifest.json`) so Colab disconnects resume from the last completed batch.
  - `pdf2epub build-epub`: fast CPU-only assembly from the workspace; hand-edit any `page_XXXX.md` or metadata on Drive and rebuild immediately.
- **Deterministic Turkish post-processing** (no LLM rewriting):
  - Unicode NFC, Turkish-safe casing (`I/ı`, `İ/i`), line-break de-hyphenation (preserving numeric ranges and proper-noun compounds), running header/footer/page-number stripping, and cross-page paragraph stitching.
- **EPUB 3 + EPUB 2 NCX**:
  - Navigable TOC (`nav.xhtml` + `toc.ncx`), Turkish chapter detection, per-chapter renumbered interactive EPUB 3 footnotes (`noteref` / `aside`), auto-detected cover image, lean optimized figures (`max 1600px`), and dark-mode friendly CSS.
- **QA & A/B Comparison**:
  - Auto-retry on VLM degeneration loops, batch continue-on-error, `qa_report.md` / `qa_report.json`, and standalone `review.html` for **flagged pages only**.
  - `pdf2epub compare` generates a 3-column side-by-side HTML report comparing Qwen3-VL-8B and Chandra OCR 2 on a sample page range.

## Quick Start (Google Colab)

Open [`notebooks/turkish_pdf2epub_colab.ipynb`](notebooks/turkish_pdf2epub_colab.ipynb) in Google Colab Pro/Pro+ with an L4 or A100 GPU runtime.

## CLI Usage

```bash
# Install locally (CPU-only for build-epub and tests)
pip install -e ".[dev]"

# Install with GPU inference dependencies (Google Colab / CUDA Linux)
pip install -e ".[gpu]"

# Stage 1: OCR (resumable)
pdf2epub ocr /path/to/book_or_folder --work-dir ./work --backend qwen3-vl

# Stage 2: Fast CPU EPUB build with optional online metadata and cover
pdf2epub build-epub ./work --output-dir ./epubs --fetch-metadata

# Combined end-to-end (also accepts --fetch-metadata)
pdf2epub convert /path/to/book.pdf --work-dir ./work --output-dir ./epubs

# A/B compare Qwen3-VL vs Chandra OCR 2 on sample pages
pdf2epub compare /path/to/book.pdf --output-dir ./compare --pages 1-15
```

`--fetch-metadata` sends the book's ISBN or title and author to Kobo, Amazon, and Goodreads during EPUB assembly. It never uploads the PDF. The build embeds metadata and cover art from a matching listing; `--title`, `--author`, and `--cover` still take precedence. If sites block the request or the edition is ambiguous, the build keeps the local metadata and cover.
