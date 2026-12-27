"""Tests for resumable OCR, batch continue-on-error, A/B compare, and Colab notebook validity."""

from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from pdf2epub.cli import app
from pdf2epub.compare import run_ab_compare
from pdf2epub.config import PipelineConfig, PreprocessConfig
from pdf2epub.models import PageOCRResult, PageQAFlags
from pdf2epub.pipeline import run_build_epub, run_ocr
from pdf2epub.preprocess import PreprocessedPage


class _StubBackend:
    def __init__(self, name: str = "qwen3-vl", fail_on: set[int] | None = None) -> None:
        self.name = name
        self.fail_on = fail_on or set()
        self.loaded = False
        self.unloaded = False
        self.calls: list[int] = []

    def load(self) -> None:
        self.loaded = True

    def ocr_batch(
        self, pages: list[PreprocessedPage], figures_dir: Path
    ) -> list[PageOCRResult]:
        out: list[PageOCRResult] = []
        for p in pages:
            self.calls.append(p.source_pdf_page)
            if p.source_pdf_page in self.fail_on:
                raise RuntimeError("Simulated GPU error")
            out.append(
                PageOCRResult(
                    page_index=p.page_index,
                    source_pdf_page=p.source_pdf_page,
                    spread_side=p.spread_side,
                    backend=self.name,
                    status="ok",
                    markdown=(
                        f"# Bölüm {p.page_index}\n\n"
                        f"{self.name} tarafından işlenmiş Türkçe metin — çağdaş şekiller ve ışıklar."
                    ),
                    qa=PageQAFlags(
                        auto_split_spread=p.spread_side is not None,
                        spread_side=p.spread_side,
                    ),
                )
            )
        return out

    def unload(self) -> None:
        self.unloaded = True


def test_resumable_ocr_skips_completed_pages(tmp_path: Path, sample_turkish_pdf: Path):
    work_dir = tmp_path / "work"
    cfg = PipelineConfig(preprocess=PreprocessConfig(dpi=100, auto_split_spreads=False))

    # First run: process only page 1
    b1 = _StubBackend("qwen3-vl")
    run_ocr(sample_turkish_pdf, work_dir, config=cfg, pages_spec="1", backend_instance=b1)
    assert b1.calls == [1]

    # Second run: full PDF -> should skip page 1 and process only pages 2 and 3
    b2 = _StubBackend("qwen3-vl")
    workspaces, errors = run_ocr(sample_turkish_pdf, work_dir, config=cfg, backend_instance=b2)
    assert not errors
    assert b2.calls == [2, 3]
    assert len(workspaces) == 1

    # Stage 2 build-epub works cleanly on CPU
    epubs = run_build_epub(work_dir, tmp_path / "epubs", config=cfg)
    assert len(epubs) == 1
    assert epubs[0].exists()


def test_batch_mode_continues_past_corrupt_pdf(tmp_path: Path, sample_turkish_pdf: Path):
    in_dir = tmp_path / "input"
    in_dir.mkdir()
    (in_dir / "a_corrupt.pdf").write_bytes(b"NOT A VALID PDF FILE")
    valid_copy = in_dir / "b_valid.pdf"
    valid_copy.write_bytes(sample_turkish_pdf.read_bytes())

    cfg = PipelineConfig(preprocess=PreprocessConfig(dpi=100, auto_split_spreads=False))
    stub = _StubBackend("qwen3-vl")
    workspaces, errors = run_ocr(in_dir, tmp_path / "work", config=cfg, backend_instance=stub)

    assert len(errors) == 1
    assert errors[0][0].name == "a_corrupt.pdf"
    assert len(workspaces) == 1
    assert workspaces[0].root_dir.name == "b-valid"


def test_ab_compare_generates_html_and_json(tmp_path: Path, sample_turkish_pdf: Path):
    cfg = PipelineConfig(preprocess=PreprocessConfig(dpi=100, auto_split_spreads=False))
    ba = _StubBackend("qwen3-vl")
    bb = _StubBackend("chandra")
    report = run_ab_compare(
        sample_turkish_pdf,
        tmp_path / "compare",
        pages_spec="1-2",
        config=cfg,
        backends=(ba, bb),
    )
    assert report.exists()
    assert ba.loaded and ba.unloaded
    assert bb.loaded and bb.unloaded

    summary = json.loads((tmp_path / "compare" / "compare_summary.json").read_text(encoding="utf-8"))
    assert len(summary["backends"]) == 2
    assert summary["backends"][0]["backend"] == "qwen3-vl"
    assert summary["backends"][1]["backend"] == "chandra"

    html_text = report.read_text(encoding="utf-8")
    assert "qwen3-vl" in html_text
    assert "chandra" in html_text
    assert "data:image/jpeg;base64," in html_text


def test_cli_help_and_notebook_flag_consistency():
    runner = CliRunner()
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    subcommands = ["ocr", "build-epub", "convert", "compare"]
    help_outputs: dict[str, str] = {}
    for cmd in subcommands:
        res = runner.invoke(app, [cmd, "--help"], env={"COLUMNS": "160", "NO_COLOR": "1"})
        assert res.exit_code == 0, res.output
        help_outputs[cmd] = ansi_re.sub("", res.output)

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "turkish_pdf2epub_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    # Every CLI flag referenced in notebook cells should appear in corresponding --help
    all_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    for flag in re.findall(r'"(--[a-z-]+)"', all_source):
        assert any(flag in out for out in help_outputs.values()), f"Unknown flag in notebook: {flag}"
