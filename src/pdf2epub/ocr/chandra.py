"""Chandra OCR 2 backend using native data-bbox / data-label HTML layout blocks."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag
from PIL import Image

from pdf2epub.config import GpuProfile, OCRConfig, PreprocessConfig, detect_gpu_profile
from pdf2epub.layout import FigureCropper
from pdf2epub.models import BoundingBox, FigureRef, PageOCRResult, PageQAFlags
from pdf2epub.ocr.base import (
    detect_degeneration,
    image_to_data_url,
    release_gpu_memory,
    retry_sampling_params,
)
from pdf2epub.ocr.prompts import get_chandra_layout_prompt
from pdf2epub.preprocess import PreprocessedPage

GenerateFn = Callable[[list[Image.Image], list[str], dict[str, float]], list[str]]

_CHANDRA_FIGURE_LABELS = {"image", "figure", "picture", "diagram", "chart"}
_CHANDRA_HEADER_LABELS = {"page-header", "header"}
_CHANDRA_FOOTER_LABELS = {"page-footer", "footer"}
_CHANDRA_TITLE_LABELS = {"title"}
_CHANDRA_SECTION_LABELS = {"section-header", "subtitle"}
_CHANDRA_CAPTION_LABELS = {"caption", "figure-caption", "table-caption"}
_CHANDRA_FOOTNOTE_LABELS = {"footnote", "page-footnote"}


@dataclass
class ChandraBlock:
    label: str
    bbox: BoundingBox
    content_html: str
    text: str


def _parse_bbox_attr(raw_bbox: str | list[float] | None, image_size: tuple[int, int]) -> BoundingBox:
    w, h = image_size
    if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
        nums = [float(v) for v in raw_bbox]
        # chandra.output.parse_chunks already scales to pixels if any coord > 1000 or max > 1
        if max(nums) <= 1000 and (w > 1000 or h > 1000):
            return BoundingBox(
                x0=int(round(nums[0] * w / 1000.0)),
                y0=int(round(nums[1] * h / 1000.0)),
                x1=int(round(nums[2] * w / 1000.0)),
                y1=int(round(nums[3] * h / 1000.0)),
            )
        return BoundingBox(
            x0=int(round(nums[0])),
            y0=int(round(nums[1])),
            x1=int(round(nums[2])),
            y1=int(round(nums[3])),
        )

    if isinstance(raw_bbox, str) and raw_bbox.strip():
        parts = re.findall(r"-?\d+(?:\.\d+)?", raw_bbox)
        if len(parts) == 4:
            x0, y0, x1, y1 = (float(p) for p in parts)
            return BoundingBox(
                x0=int(round(x0 * w / 1000.0)),
                y0=int(round(y0 * h / 1000.0)),
                x1=int(round(x1 * w / 1000.0)),
                y1=int(round(y1 * h / 1000.0)),
            )

    return BoundingBox(x0=0, y0=0, x1=w, y1=h)


def _html_table_to_markdown(table_tag: Tag) -> str:
    rows: list[list[str]] = []
    for tr in table_tag.find_all("tr"):
        cells = [
            re.sub(r"\s+", " ", c.get_text(" ", strip=True))
            for c in tr.find_all(["th", "td"])
        ]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _clean_block_text(tag: Tag) -> str:
    table = tag.find("table")
    if table is not None:
        return _html_table_to_markdown(table)
    # Preserve line breaks from <br> and <p>
    for br in tag.find_all("br"):
        br.replace_with("\n")
    text = tag.get_text("\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def parse_chandra_blocks(
    raw_html: str, image_size: tuple[int, int]
) -> list[ChandraBlock]:
    """Parse Chandra OCR 2 HTML output into pixel-coordinate layout blocks."""
    soup = BeautifulSoup(raw_html, "lxml")
    divs = soup.find_all("div", attrs={"data-label": True})

    blocks: list[ChandraBlock] = []
    for div in divs:
        if not isinstance(div, Tag):
            continue
        label = str(div.get("data-label", "text")).strip().lower()
        bbox = _parse_bbox_attr(div.get("data-bbox"), image_size)
        text = _clean_block_text(div)
        blocks.append(
            ChandraBlock(
                label=label,
                bbox=bbox,
                content_html=str(div),
                text=text,
            )
        )

    return blocks


def _chandra_blocks_to_markdown(
    blocks: list[ChandraBlock],
    page: PreprocessedPage,
    figures_dir: Path,
    preprocess_config: PreprocessConfig,
) -> tuple[str, list[FigureRef], list[str], list[str], bool]:
    """Convert Chandra layout blocks into Markdown + cropped figures + metadata."""
    md_parts: list[str] = []
    figures: list[FigureRef] = []
    headers: list[str] = []
    footers: list[str] = []
    footnote_counter = 0
    fig_counter = 0

    w, h = page.display_image.size
    page_area = max(1, w * h)
    fig_area_total = 0
    text_area_total = 0

    consumed_indices: set[int] = set()

    for idx, block in enumerate(blocks):
        if idx in consumed_indices:
            continue

        lbl = block.label
        if lbl in _CHANDRA_HEADER_LABELS:
            if block.text:
                headers.append(block.text)
            continue
        if lbl in _CHANDRA_FOOTER_LABELS:
            if block.text:
                footers.append(block.text)
            continue

        if lbl in _CHANDRA_FIGURE_LABELS:
            fig_counter += 1
            fig_area_total += block.bbox.area

            # Attach adjacent caption block if present
            caption = ""
            if idx + 1 < len(blocks) and blocks[idx + 1].label in _CHANDRA_CAPTION_LABELS:
                caption = blocks[idx + 1].text.replace("\n", " ").strip()
                consumed_indices.add(idx + 1)
            elif (
                idx > 0
                and (idx - 1) not in consumed_indices
                and blocks[idx - 1].label in _CHANDRA_CAPTION_LABELS
            ):
                caption = blocks[idx - 1].text.replace("\n", " ").strip()

            img_bytes, ext = FigureCropper.crop_and_optimize(
                display_image=page.display_image,
                bbox=block.bbox,
                max_px=preprocess_config.max_figure_px,
                fmt=preprocess_config.figure_format,
                quality=preprocess_config.figure_jpeg_quality,
            )
            fname = f"p{page.page_index:04d}_fig{fig_counter:02d}.{ext}"
            (figures_dir / fname).write_bytes(img_bytes)
            figures.append(
                FigureRef(
                    id=f"FIGURE_{fig_counter}",
                    filename=fname,
                    bbox=block.bbox,
                    caption=caption,
                    placed_inline=True,
                )
            )
            md_parts.append(f"![{caption}](figures/{fname})")
            continue

        if lbl in _CHANDRA_CAPTION_LABELS:
            if block.text:
                md_parts.append(f"*{block.text}*")
            continue

        if lbl in _CHANDRA_TITLE_LABELS:
            if block.text:
                md_parts.append(f"# {block.text}")
            continue

        if lbl in _CHANDRA_SECTION_LABELS:
            if block.text:
                md_parts.append(f"## {block.text}")
            continue

        if lbl in _CHANDRA_FOOTNOTE_LABELS:
            if block.text:
                m = re.match(r"^(\d{1,3})[\.\)\s]+(.+)$", block.text, re.DOTALL)
                if m:
                    fn_num = m.group(1)
                    fn_body = m.group(2).strip()
                else:
                    footnote_counter += 1
                    fn_num = str(footnote_counter)
                    fn_body = block.text.strip()
                md_parts.append(f"[^{fn_num}]: {fn_body}")
            continue

        if lbl == "list-item":
            if block.text:
                md_parts.append(f"- {block.text}")
            continue

        text_area_total += block.bbox.area
        if block.text:
            md_parts.append(block.text)

    is_cover_candidate = False
    if page.page_index == 1 and figures:
        is_cover_candidate = any(
            f.bbox.area / page_area >= 0.55 for f in figures
        ) or (
            (fig_area_total / page_area) >= 0.35
            and (text_area_total / page_area) <= 0.12
        )

    markdown = "\n\n".join(part for part in md_parts if part.strip()).strip()
    return markdown, figures, headers, footers, is_cover_candidate


class ChandraBackend:
    """Chandra OCR 2 backend using native data-bbox/data-label HTML blocks."""

    name = "chandra"

    def __init__(
        self,
        ocr_config: OCRConfig,
        preprocess_config: PreprocessConfig,
        gpu_profile: GpuProfile | None = None,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.ocr_config = ocr_config
        self.preprocess_config = preprocess_config
        self.gpu_profile = gpu_profile or detect_gpu_profile()
        self.model_id = ocr_config.model_id or self.gpu_profile.chandra_model_id
        self._generate_fn = generate_fn
        self._prompt = get_chandra_layout_prompt()
        self._llm: Any = None
        self._hf_model: Any = None
        self._hf_processor: Any = None
        self._engine_kind: str | None = None

    def load(self) -> None:
        if self._generate_fn is not None:
            self._engine_kind = "injected"
            return

        if self.ocr_config.use_vllm:
            try:
                from vllm import LLM  # type: ignore[import-not-found]

                self._llm = LLM(
                    model=self.model_id,
                    dtype="bfloat16",
                    max_model_len=max(8192, min(18000, self.gpu_profile.max_model_len)),
                    max_num_seqs=self.gpu_profile.max_num_seqs,
                    gpu_memory_utilization=min(0.88, self.gpu_profile.gpu_memory_utilization),
                    enforce_eager=self.gpu_profile.enforce_eager,
                    limit_mm_per_prompt={"image": 1, "video": 0},
                    trust_remote_code=True,
                )
                self._engine_kind = "vllm"
                return
            except ImportError:
                pass

        import torch  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForImageTextToText,
            AutoProcessor,
        )

        self._hf_processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._hf_model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self._engine_kind = "transformers"

    def _run_generation(
        self,
        images: list[Image.Image],
        prompts: list[str],
        sampling: dict[str, float],
    ) -> list[str]:
        if self._generate_fn is not None:
            return self._generate_fn(images, prompts, sampling)

        if self._engine_kind is None:
            self.load()

        if self._engine_kind == "vllm":
            from vllm import SamplingParams  # type: ignore[import-not-found]

            conversations = [
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": image_to_data_url(img, fmt="PNG")},
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                for img, prompt in zip(images, prompts, strict=True)
            ]
            params = SamplingParams(
                temperature=sampling["temperature"],
                top_p=sampling["top_p"],
                repetition_penalty=sampling["repetition_penalty"],
                max_tokens=max(self.ocr_config.max_tokens, 8192),
            )
            outputs = self._llm.chat(conversations, sampling_params=params, use_tqdm=False)
            return [o.outputs[0].text for o in outputs]

        import torch  # type: ignore[import-not-found]

        texts: list[str] = []
        for img, prompt in zip(images, prompts, strict=True):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text_prompt = self._hf_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._hf_processor(
                text=[text_prompt], images=[img], return_tensors="pt"
            ).to(self._hf_model.device)
            do_sample = sampling["temperature"] > 0.0
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max(self.ocr_config.max_tokens, 8192),
                "repetition_penalty": sampling["repetition_penalty"],
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = sampling["temperature"]
                gen_kwargs["top_p"] = sampling["top_p"]
            with torch.no_grad():
                generated = self._hf_model.generate(**inputs, **gen_kwargs)
            trimmed = generated[0][inputs["input_ids"].shape[1] :]
            texts.append(
                self._hf_processor.decode(trimmed, skip_special_tokens=True)
            )
        return texts

    def _raw_to_result(
        self, raw_html: str, page: PreprocessedPage, figures_dir: Path
    ) -> tuple[str, list[FigureRef], list[str], list[str], bool]:
        blocks = parse_chandra_blocks(raw_html, page.display_image.size)
        if blocks:
            return _chandra_blocks_to_markdown(
                blocks, page, figures_dir, self.preprocess_config
            )
        # Fallback if Chandra emitted plain text without layout divs
        soup = BeautifulSoup(raw_html, "lxml")
        plain = soup.get_text("\n").strip()
        return plain, [], [], [], False

    def ocr_batch(
        self, pages: list[PreprocessedPage], figures_dir: Path
    ) -> list[PageOCRResult]:
        if self._engine_kind is None:
            self.load()

        figures_dir.mkdir(parents=True, exist_ok=True)
        results: list[PageOCRResult | None] = [None] * len(pages)
        active_slots: list[int] = []
        active_pages: list[PreprocessedPage] = []
        active_images: list[Image.Image] = []
        active_prompts: list[str] = []

        for slot, page in enumerate(pages):
            if page.is_blank:
                results[slot] = PageOCRResult(
                    page_index=page.page_index,
                    source_pdf_page=page.source_pdf_page,
                    spread_side=page.spread_side,
                    backend=self.name,
                    status="ok",
                    markdown="",
                    raw_output="",
                    latency_s=0.0,
                    qa=PageQAFlags(
                        blank=True,
                        auto_split_spread=page.spread_side is not None,
                        spread_side=page.spread_side,
                        deskew_angle=page.deskew_angle,
                    ),
                )
                continue

            active_slots.append(slot)
            active_pages.append(page)
            active_images.append(page.ocr_image)
            active_prompts.append(self._prompt)

        if not active_pages:
            return [r for r in results if r is not None]

        t0 = time.perf_counter()
        raw_outputs = self._run_generation(
            active_images, active_prompts, retry_sampling_params(0)
        )
        batch_latency = (time.perf_counter() - t0) / max(1, len(active_pages))

        for i, slot in enumerate(active_slots):
            page = active_pages[i]
            raw = raw_outputs[i]
            md, figs, headers, footers, is_cover = self._raw_to_result(
                raw, page, figures_dir
            )
            reason = detect_degeneration(md, is_blank_image=page.is_blank)
            retry_count = 0
            page_latency = batch_latency

            while reason is not None and retry_count < self.ocr_config.max_retries:
                retry_count += 1
                rt0 = time.perf_counter()
                raw = self._run_generation(
                    [active_images[i]],
                    [active_prompts[i]],
                    retry_sampling_params(retry_count),
                )[0]
                page_latency += time.perf_counter() - rt0
                md, figs, headers, footers, is_cover = self._raw_to_result(
                    raw, page, figures_dir
                )
                reason = detect_degeneration(md, is_blank_image=page.is_blank)

            low_density = (not page.is_blank) and (len(md.strip()) < 60) and not figs
            results[slot] = PageOCRResult(
                page_index=page.page_index,
                source_pdf_page=page.source_pdf_page,
                spread_side=page.spread_side,
                backend=self.name,
                status="failed" if reason is not None else "ok",
                markdown=md,
                raw_output=raw,
                figures=figs,
                detected_headers=headers,
                detected_footers=footers,
                is_cover_candidate=is_cover,
                latency_s=round(page_latency, 3),
                qa=PageQAFlags(
                    retried=retry_count > 0,
                    retry_count=retry_count,
                    low_density=low_density,
                    blank=page.is_blank,
                    auto_split_spread=page.spread_side is not None,
                    spread_side=page.spread_side,
                    deskew_angle=page.deskew_angle,
                    error=reason if reason is not None else None,
                ),
            )

        return [r for r in results if r is not None]

    def unload(self) -> None:
        llm_ref = self._llm
        self._llm = None
        self._hf_model = None
        self._hf_processor = None
        self._engine_kind = None
        release_gpu_memory(llm_ref)
