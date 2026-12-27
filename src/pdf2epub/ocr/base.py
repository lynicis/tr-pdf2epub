"""OCRBackend protocol, degeneration detection, retry params, and GPU teardown."""

from __future__ import annotations

import base64
import contextlib
import gc
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from PIL import Image

from pdf2epub.models import PageOCRResult
from pdf2epub.preprocess import PreprocessedPage


@runtime_checkable
class OCRBackend(Protocol):
    name: str

    def load(self) -> None: ...

    def ocr_batch(
        self, pages: list[PreprocessedPage], figures_dir: Path
    ) -> list[PageOCRResult]: ...

    def unload(self) -> None: ...


_REPEATED_SPAN_RE = re.compile(r"(.{20,}?)\1{4,}", re.DOTALL)


def detect_degeneration(text: str, is_blank_image: bool) -> str | None:
    """Return a reason code if OCR output looks empty, looped, or runaway."""
    if is_blank_image:
        return None

    stripped = text.strip()
    if len(stripped) < 10:
        return "empty_on_nonblank"

    if len(stripped) > 18000:
        return "runaway_length"

    # Consecutive identical long lines (common VLM repetition loop)
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if lines:
        run_count = 1
        prev = lines[0]
        for ln in lines[1:]:
            if ln == prev and len(ln) >= 6:
                run_count += 1
                if run_count >= 6:
                    return "repetition_loop"
            else:
                prev = ln
                run_count = 1

    # Substring repetition loop (>= 20 chars repeated >= 5 times consecutively)
    if _REPEATED_SPAN_RE.search(stripped):
        return "repetition_loop"

    return None


def retry_sampling_params(attempt: int) -> dict[str, float]:
    """Escalate sampling diversity and repetition penalty across retries."""
    if attempt <= 0:
        return {"temperature": 0.0, "top_p": 0.1, "repetition_penalty": 1.05}
    if attempt == 1:
        return {"temperature": 0.2, "top_p": 0.85, "repetition_penalty": 1.18}
    return {"temperature": 0.35, "top_p": 0.9, "repetition_penalty": 1.25}


def image_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image as a base64 data URL for vLLM multimodal chat."""
    buf = BytesIO()
    rgb = image.convert("RGB")
    if fmt.upper() == "JPEG":
        rgb.save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    else:
        rgb.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def strip_markdown_fences(text: str) -> str:
    """Strip outer ```markdown ... ``` wrappers if a VLM emits them."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def release_gpu_memory(llm_obj: Any = None) -> None:
    """Best-effort clean teardown of an in-process vLLM engine and CUDA cache."""
    if llm_obj is not None:
        try:
            engine = getattr(llm_obj, "llm_engine", None)
            engine_core = getattr(engine, "engine_core", None)
            shutdown = getattr(engine_core, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            pass

        with contextlib.suppress(Exception):
            del llm_obj

    # Tear down vLLM distributed state when installed
    try:
        from vllm.distributed.parallel_state import (  # type: ignore[import-not-found]
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        with contextlib.suppress(Exception):
            destroy_model_parallel()
        with contextlib.suppress(Exception):
            destroy_distributed_environment()
    except Exception:
        pass

    gc.collect()

    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
