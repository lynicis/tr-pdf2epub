"""Domain data models for pdf2epub."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class BoundingBox(BaseModel):
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def area(self) -> int:
        return self.width * self.height

    def clamp(self, image_width: int, image_height: int, pad: int = 0) -> BoundingBox:
        return BoundingBox(
            x0=max(0, min(image_width, self.x0 - pad)),
            y0=max(0, min(image_height, self.y0 - pad)),
            x1=max(0, min(image_width, self.x1 + pad)),
            y1=max(0, min(image_height, self.y1 + pad)),
        )

    def iou(self, other: BoundingBox) -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        if inter == 0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


class FigureRef(BaseModel):
    id: str
    filename: str
    bbox: BoundingBox
    caption: str = ""
    placed_inline: bool = True


class PageQAFlags(BaseModel):
    retried: bool = False
    retry_count: int = 0
    low_density: bool = False
    blank: bool = False
    auto_split_spread: bool = False
    spread_side: Literal["L", "R"] | None = None
    deskew_angle: float = 0.0
    unplaced_figures: int = 0
    unmatched_footnotes: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def is_flagged(self) -> bool:
        return bool(
            self.retried
            or self.low_density
            or self.unplaced_figures > 0
            or self.unmatched_footnotes
            or self.error
        )


class PageOCRResult(BaseModel):
    page_index: int
    source_pdf_page: int
    spread_side: Literal["L", "R"] | None = None
    backend: str
    status: Literal["ok", "failed", "embedded"] = "ok"
    markdown: str = ""
    raw_output: str = ""
    figures: list[FigureRef] = Field(default_factory=list)
    detected_headers: list[str] = Field(default_factory=list)
    detected_footers: list[str] = Field(default_factory=list)
    is_cover_candidate: bool = False
    latency_s: float = 0.0
    qa: PageQAFlags = Field(default_factory=PageQAFlags)


class BookMetadata(BaseModel):
    title: str
    author: str = "Bilinmiyor"
    language: str = "tr"
    identifier: str
    cover_filename: str | None = None


class BookManifest(BaseModel):
    book_slug: str
    source_pdf: str
    total_source_pages: int
    total_logical_pages: int = 0
    backend: str
    metadata: BookMetadata
    completed_pages: list[int] = Field(default_factory=list)
    failed_pages: list[int] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class Chapter(BaseModel):
    index: int
    title: str
    slug: str
    html_body: str
    footnotes: list[tuple[str, str]] = Field(default_factory=list)
    figure_filenames: list[str] = Field(default_factory=list)
