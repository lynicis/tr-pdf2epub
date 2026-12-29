"""Configuration models and GPU profile detection."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GpuProfile(BaseModel):
    """Hardware-tuned vLLM inference profile for Colab Pro/Pro+ GPUs."""

    name: str
    vram_gb: float
    qwen_model_id: str
    chandra_model_id: str = "datalab-to/chandra-ocr-2"
    dtype: Literal["bfloat16", "auto"]
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float
    enforce_eager: bool


def _query_cuda_vram_gb() -> tuple[str, float] | None:
    """Lazily query CUDA device name and VRAM without hard-requiring torch."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(0)
        return str(props.name), float(props.total_memory) / (1024**3)
    except Exception:
        return None


def detect_gpu_profile(vram_gb_override: float | None = None) -> GpuProfile:
    """Select an FP8 (L4 24GB) or BF16 (A100 40/80GB) inference profile."""
    if vram_gb_override is not None:
        vram_gb = float(vram_gb_override)
        device_name = f"override-{vram_gb:.0f}GB"
    else:
        info = _query_cuda_vram_gb()
        if info is None:
            device_name = "cpu-or-l4-default"
            vram_gb = 24.0
        else:
            device_name, vram_gb = info

    if vram_gb >= 36.0:
        return GpuProfile(
            name=device_name,
            vram_gb=round(vram_gb, 2),
            qwen_model_id="Qwen/Qwen3-VL-8B-Instruct",
            chandra_model_id="datalab-to/chandra-ocr-2",
            dtype="bfloat16",
            max_model_len=16384,
            max_num_seqs=16,
            gpu_memory_utilization=0.90,
            enforce_eager=False,
        )

    return GpuProfile(
        name=device_name,
        vram_gb=round(vram_gb, 2),
        qwen_model_id="Qwen/Qwen3-VL-8B-Instruct-FP8",
        chandra_model_id="datalab-to/chandra-ocr-2",
        dtype="auto",
        max_model_len=8192,
        max_num_seqs=6,
        gpu_memory_utilization=0.88,
        enforce_eager=True,
    )


class PreprocessConfig(BaseModel):
    dpi: int = Field(default=250, ge=72, le=600)
    auto_split_spreads: bool = True
    spread_aspect_threshold: float = Field(default=1.22, gt=1.0)
    auto_deskew: bool = True
    deskew_max_angle: float = Field(default=4.0, gt=0.0, le=15.0)
    deskew_min_apply: float = Field(default=0.4, ge=0.0)
    enhance_for_ocr: bool = True
    prefer_embedded_text: bool = False
    max_figure_px: int = Field(default=1600, ge=256, le=4096)
    figure_format: Literal["jpeg", "png"] = "jpeg"
    figure_jpeg_quality: int = Field(default=88, ge=50, le=100)


class OCRConfig(BaseModel):
    backend: Literal["qwen3-vl", "chandra"] = "qwen3-vl"
    model_id: str | None = None
    batch_size: int = Field(default=8, ge=1, le=64)
    max_tokens: int = Field(default=4096, ge=256, le=16384)
    max_retries: int = Field(default=2, ge=0, le=5)
    use_vllm: bool = True
    doclayout_conf: float = Field(default=0.25, gt=0.0, le=1.0)
    doclayout_imgsz: int = Field(default=1024, ge=320, le=2048)
    device: str = "auto"


class EpubConfig(BaseModel):
    title: str | None = None
    author: str | None = None
    language: str = "tr"
    cover_path: str | None = None
    fetch_metadata: bool = False
    auto_detect_cover: bool = True
    strip_headers_footers: bool = True
    link_footnotes: bool = True
    stitch_paragraphs: bool = True


class PipelineConfig(BaseModel):
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    epub: EpubConfig = Field(default_factory=EpubConfig)
