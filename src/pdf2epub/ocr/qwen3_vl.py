"""Qwen3-VL-8B-Instruct + DocLayout-YOLO OCR backend."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from pdf2epub.config import GpuProfile, OCRConfig, PreprocessConfig, detect_gpu_profile
from pdf2epub.layout import (
    FIGURE_LABELS,
    DocLayoutDetector,
    FigureCropper,
    LayoutBox,
    is_full_bleed_cover,
)
from pdf2epub.models import FigureRef, PageOCRResult, PageQAFlags
from pdf2epub.ocr.base import (
    detect_degeneration,
    image_to_data_url,
    release_gpu_memory,
    retry_sampling_params,
    strip_markdown_fences,
)
from pdf2epub.ocr.prompts import build_qwen3_prompt
from pdf2epub.preprocess import PreprocessedPage

# Type alias for injectable generator (tests/mocks):
# generate_fn(images, prompts, sampling_params) -> list[str]
GenerateFn = Callable[[list[Image.Image], list[str], dict[str, float]], list[str]]

_FIGURE_MARKER_RE = re.compile(r"\[FIGURE_(\d+)\]")
_FOOTNOTE_DEF_LINE_RE = re.compile(r"^\[\^([^\]]+)\]:\s*(.+)$")
_META_FOOTNOTE_PATTERNS = (
    "orijinal kitap sayfasından",
    "orijinal kitap sayfasının tam metnini",
    "tüm türkçe karakterleri",
    "herhangi bir düzenleme yapılmamıştır",
    "sayfa numarası ve üst bilgi gibi",
    "eklenen içerik bulunmamaktadır",
)


def _strip_hallucinated_meta_footnotes(markdown: str) -> str:
    """Drop orphan VLM self-commentary lines mistakenly formatted as [^N]: footnotes."""
    kept: list[str] = []
    for line in markdown.splitlines():
        m = _FOOTNOTE_DEF_LINE_RE.match(line.strip())
        if m:
            body_low = m.group(2).lower()
            if any(pat in body_low for pat in _META_FOOTNOTE_PATTERNS):
                continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _replace_or_append_figures(
    markdown: str, figures: list[FigureRef]
) -> tuple[str, int]:
    """Replace [FIGURE_N] markers with Markdown image tags; append omitted figures."""
    if not figures:
        return markdown, 0

    fig_by_idx = {idx: fig for idx, fig in enumerate(figures, start=1)}
    placed: set[int] = set()

    def repl(match: re.Match[str]) -> str:
        num = int(match.group(1))
        fig = fig_by_idx.get(num)
        if fig is None:
            return ""
        placed.add(num)
        fig.placed_inline = True
        caption = fig.caption.replace("\n", " ").strip()
        return f"\n\n![{caption}](figures/{fig.filename})\n\n"

    updated = _FIGURE_MARKER_RE.sub(repl, markdown)
    updated = re.sub(r"\n{3,}", "\n\n", updated).strip()

    unplaced = 0
    append_blocks: list[str] = []
    for idx, fig in enumerate(figures, start=1):
        if idx not in placed:
            fig.placed_inline = False
            unplaced += 1
            caption = fig.caption.replace("\n", " ").strip()
            append_blocks.append(f"![{caption}](figures/{fig.filename})")

    if append_blocks:
        suffix = "\n\n".join(append_blocks)
        updated = f"{updated}\n\n{suffix}".strip() if updated else suffix

    return updated, unplaced


class Qwen3VLBackend:
    """Open-weights Qwen3-VL-8B-Instruct OCR backend paired with DocLayout-YOLO."""

    name = "qwen3-vl"

    def __init__(
        self,
        ocr_config: OCRConfig,
        preprocess_config: PreprocessConfig,
        gpu_profile: GpuProfile | None = None,
        layout_detector: Any | None = None,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.ocr_config = ocr_config
        self.preprocess_config = preprocess_config
        self.gpu_profile = gpu_profile or detect_gpu_profile()
        self.model_id = ocr_config.model_id or self.gpu_profile.qwen_model_id
        self._layout_detector = layout_detector or DocLayoutDetector(
            conf=ocr_config.doclayout_conf,
            imgsz=ocr_config.doclayout_imgsz,
            device=ocr_config.device,
        )
        self._generate_fn = generate_fn
        self._llm: Any = None
        self._hf_model: Any = None
        self._hf_processor: Any = None
        self._engine_kind: str | None = None

    def load(self) -> None:
        if self._generate_fn is not None:
            self._engine_kind = "injected"
            return

        if hasattr(self._layout_detector, "load"):
            self._layout_detector.load()

        if self.ocr_config.use_vllm:
            try:
                from vllm import LLM  # type: ignore[import-not-found]

                self._llm = LLM(
                    model=self.model_id,
                    dtype=self.gpu_profile.dtype,
                    max_model_len=self.gpu_profile.max_model_len,
                    max_num_seqs=self.gpu_profile.max_num_seqs,
                    gpu_memory_utilization=self.gpu_profile.gpu_memory_utilization,
                    enforce_eager=self.gpu_profile.enforce_eager,
                    limit_mm_per_prompt={"image": 1, "video": 0},
                    trust_remote_code=True,
                )
                self._engine_kind = "vllm"
                return
            except ImportError:
                pass

        # HuggingFace Transformers fallback
        import torch  # type: ignore[import-not-found]
        from transformers import AutoProcessor  # type: ignore[import-not-found]

        try:
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForImageTextToText as AutoVLM,
            )
        except ImportError:
            from transformers import (  # type: ignore[import-not-found]
                Qwen3VLForConditionalGeneration as AutoVLM,
            )

        self._hf_processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._hf_model = AutoVLM.from_pretrained(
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
                max_tokens=self.ocr_config.max_tokens,
            )
            outputs = self._llm.chat(conversations, sampling_params=params, use_tqdm=False)
            return [o.outputs[0].text for o in outputs]

        # Transformers fallback (sequential per image)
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
                "max_new_tokens": self.ocr_config.max_tokens,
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

    def ocr_batch(
        self, pages: list[PreprocessedPage], figures_dir: Path
    ) -> list[PageOCRResult]:
        if self._engine_kind is None:
            self.load()

        figures_dir.mkdir(parents=True, exist_ok=True)
        results: list[PageOCRResult | None] = [None] * len(pages)

        # Prepare active (non-blank) pages with layout detection & figure crops
        active_slots: list[int] = []
        active_pages: list[PreprocessedPage] = []
        active_images: list[Image.Image] = []
        active_prompts: list[str] = []
        active_figures: list[list[FigureRef]] = []
        active_covers: list[bool] = []

        for slot, page in enumerate(pages):
            qa = PageQAFlags(
                blank=page.is_blank,
                auto_split_spread=page.spread_side is not None,
                spread_side=page.spread_side,
                deskew_angle=page.deskew_angle,
            )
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
                    qa=qa,
                )
                continue

            boxes: list[LayoutBox] = []
            try:
                boxes = self._layout_detector.detect(page.display_image)
            except Exception:
                boxes = []

            cover_candidate = page.page_index == 1 and is_full_bleed_cover(
                page.display_image.size, boxes
            )

            figure_boxes = [
                b.bbox for b in boxes if b.label.lower() in FIGURE_LABELS
            ]
            fig_refs: list[FigureRef] = []
            for fig_idx, bbox in enumerate(figure_boxes, start=1):
                img_bytes, ext = FigureCropper.crop_and_optimize(
                    display_image=page.display_image,
                    bbox=bbox,
                    max_px=self.preprocess_config.max_figure_px,
                    fmt=self.preprocess_config.figure_format,
                    quality=self.preprocess_config.figure_jpeg_quality,
                )
                fname = f"p{page.page_index:04d}_fig{fig_idx:02d}.{ext}"
                (figures_dir / fname).write_bytes(img_bytes)
                fig_refs.append(
                    FigureRef(
                        id=f"FIGURE_{fig_idx}",
                        filename=fname,
                        bbox=bbox,
                    )
                )

            guided_img = (
                FigureCropper.draw_figure_guides(page.ocr_image, figure_boxes)
                if figure_boxes
                else page.ocr_image
            )

            active_slots.append(slot)
            active_pages.append(page)
            active_images.append(guided_img)
            active_prompts.append(build_qwen3_prompt(len(fig_refs)))
            active_figures.append(fig_refs)
            active_covers.append(cover_candidate)

        if not active_pages:
            return [r for r in results if r is not None]

        # Attempt 0 batched across active pages
        t0 = time.perf_counter()
        raw_outputs = self._run_generation(
            active_images, active_prompts, retry_sampling_params(0)
        )
        batch_latency = (time.perf_counter() - t0) / max(1, len(active_pages))

        for i, slot in enumerate(active_slots):
            page = active_pages[i]
            fig_refs = active_figures[i]
            raw = raw_outputs[i]
            cleaned = strip_markdown_fences(raw)
            reason = detect_degeneration(cleaned, is_blank_image=page.is_blank)
            retry_count = 0
            page_latency = batch_latency

            # Retry only degenerated pages with higher diversity / penalty
            while reason is not None and retry_count < self.ocr_config.max_retries:
                retry_count += 1
                rt0 = time.perf_counter()
                retry_out = self._run_generation(
                    [active_images[i]],
                    [active_prompts[i]],
                    retry_sampling_params(retry_count),
                )[0]
                page_latency += time.perf_counter() - rt0
                raw = retry_out
                cleaned = strip_markdown_fences(raw)
                reason = detect_degeneration(cleaned, is_blank_image=page.is_blank)

            final_md, unplaced_count = _replace_or_append_figures(
                _strip_hallucinated_meta_footnotes(cleaned), fig_refs
            )
            low_density = (not page.is_blank) and (len(final_md.strip()) < 60) and not fig_refs

            qa = PageQAFlags(
                retried=retry_count > 0,
                retry_count=retry_count,
                low_density=low_density,
                blank=page.is_blank,
                auto_split_spread=page.spread_side is not None,
                spread_side=page.spread_side,
                deskew_angle=page.deskew_angle,
                unplaced_figures=unplaced_count,
                error=reason if reason is not None else None,
            )
            results[slot] = PageOCRResult(
                page_index=page.page_index,
                source_pdf_page=page.source_pdf_page,
                spread_side=page.spread_side,
                backend=self.name,
                status="failed" if reason is not None else "ok",
                markdown=final_md,
                raw_output=raw,
                figures=fig_refs,
                is_cover_candidate=active_covers[i],
                latency_s=round(page_latency, 3),
                qa=qa,
            )

        return [r for r in results if r is not None]

    def unload(self) -> None:
        llm_ref = self._llm
        self._llm = None
        self._hf_model = None
        self._hf_processor = None
        self._engine_kind = None
        if hasattr(self._layout_detector, "unload"):
            self._layout_detector.unload()
        release_gpu_memory(llm_ref)
