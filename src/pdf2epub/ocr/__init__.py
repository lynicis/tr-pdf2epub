"""OCR backend factory."""

from __future__ import annotations

from typing import Literal

from pdf2epub.config import GpuProfile, PipelineConfig, detect_gpu_profile
from pdf2epub.ocr.base import OCRBackend
from pdf2epub.ocr.chandra import ChandraBackend
from pdf2epub.ocr.qwen3_vl import Qwen3VLBackend


def create_backend(
    name: Literal["qwen3-vl", "chandra"],
    config: PipelineConfig,
    gpu_profile: GpuProfile | None = None,
) -> OCRBackend:
    profile = gpu_profile or detect_gpu_profile()
    if name == "qwen3-vl":
        return Qwen3VLBackend(
            ocr_config=config.ocr,
            preprocess_config=config.preprocess,
            gpu_profile=profile,
        )
    if name == "chandra":
        return ChandraBackend(
            ocr_config=config.ocr,
            preprocess_config=config.preprocess,
            gpu_profile=profile,
        )
    raise ValueError(f"Unsupported OCR backend: {name!r}")


__all__ = ["OCRBackend", "Qwen3VLBackend", "ChandraBackend", "create_backend"]
