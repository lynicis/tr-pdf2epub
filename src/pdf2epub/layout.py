"""Layout detection (DocLayout-YOLO) and figure cropping/optimization."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

from pdf2epub.models import BoundingBox


@dataclass
class LayoutBox:
    label: str
    bbox: BoundingBox
    confidence: float


# DocLayout-YOLO DocStructBench label groups
FIGURE_LABELS = {"figure", "isolate_figure", "image", "picture"}
HEADER_FOOTER_LABELS = {"abandon", "page-header", "page-footer", "header", "footer"}
CAPTION_LABELS = {"figure_caption", "table_caption", "caption"}
TITLE_LABELS = {"title", "section-header"}
FOOTNOTE_LABELS = {"footnote"}
TEXT_LABELS = {"plain text", "text", "list-item", "list"}


class FigureCropper:
    """Crops figures from clean un-binarized page images and optimizes for EPUB."""

    @staticmethod
    def crop_and_optimize(
        display_image: Image.Image,
        bbox: BoundingBox,
        max_px: int = 1600,
        fmt: Literal["jpeg", "png"] = "jpeg",
        quality: int = 88,
        pad: int = 6,
    ) -> tuple[bytes, str]:
        w, h = display_image.size
        clamped = bbox.clamp(w, h, pad=pad)
        if clamped.width < 12 or clamped.height < 12:
            clamped = BoundingBox(x0=0, y0=0, x1=w, y1=h)

        cropped = display_image.crop(
            (clamped.x0, clamped.y0, clamped.x1, clamped.y1)
        ).convert("RGB")

        cw, ch = cropped.size
        if max(cw, ch) > max_px:
            ratio = max_px / float(max(cw, ch))
            new_size = (
                max(1, int(round(cw * ratio))),
                max(1, int(round(ch * ratio))),
            )
            cropped = cropped.resize(new_size, Image.LANCZOS)

        buf = BytesIO()
        if fmt == "png":
            cropped.save(buf, format="PNG", optimize=True)
            ext = "png"
        else:
            cropped.save(buf, format="JPEG", quality=quality, optimize=True)
            ext = "jpg"
        return buf.getvalue(), ext

    @staticmethod
    def encode_full_page(
        display_image: Image.Image,
        max_px: int = 1600,
        fmt: Literal["jpeg", "png"] = "jpeg",
        quality: int = 90,
    ) -> tuple[bytes, str]:
        w, h = display_image.size
        return FigureCropper.crop_and_optimize(
            display_image=display_image,
            bbox=BoundingBox(x0=0, y0=0, x1=w, y1=h),
            max_px=max_px,
            fmt=fmt,
            quality=quality,
            pad=0,
        )

    @staticmethod
    def draw_figure_guides(
        ocr_image: Image.Image, figure_boxes: list[BoundingBox]
    ) -> Image.Image:
        """Overlay clean [FIGURE_N] borders onto OCR input so VLM places inline markers."""
        if not figure_boxes:
            return ocr_image
        annotated = ocr_image.convert("RGB").copy()
        draw = ImageDraw.Draw(annotated)
        font = ImageFont.load_default()
        w, h = annotated.size

        for idx, box in enumerate(figure_boxes, start=1):
            c = box.clamp(w, h, pad=2)
            label = f"[FIGURE_{idx}]"
            draw.rectangle(
                [c.x0, c.y0, c.x1, c.y1],
                outline=(220, 38, 38),
                width=4,
            )
            badge_w = len(label) * 8 + 12
            badge_h = 20
            bx0 = c.x0
            by0 = max(0, c.y0)
            draw.rectangle(
                [bx0, by0, min(w, bx0 + badge_w), min(h, by0 + badge_h)],
                fill=(220, 38, 38),
            )
            draw.text((bx0 + 6, by0 + 4), label, fill=(255, 255, 255), font=font)
        return annotated


def is_full_bleed_cover(
    image_size: tuple[int, int], boxes: list[LayoutBox]
) -> bool:
    """Heuristic for detecting whether page 1 is a book cover image."""
    w, h = image_size
    page_area = max(1, w * h)
    if not boxes:
        return False

    fig_area = 0
    text_area = 0
    for box in boxes:
        lbl = box.label.lower()
        if lbl in FIGURE_LABELS:
            if box.bbox.area / page_area >= 0.55:
                return True
            fig_area += box.bbox.area
        elif lbl in TEXT_LABELS:
            text_area += box.bbox.area

    return (fig_area / page_area) >= 0.35 and (text_area / page_area) <= 0.12


class DocLayoutDetector:
    """Lazy wrapper around DocLayout-YOLO (DocStructBench weights)."""

    REPO_ID = "juliozhao/DocLayout-YOLO-DocStructBench"
    WEIGHT_FILE = "doclayout_yolo_docstructbench_imgsz1024.pt"

    def __init__(
        self,
        conf: float = 0.25,
        imgsz: int = 1024,
        device: str = "auto",
    ) -> None:
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from doclayout_yolo import YOLOv10  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        weights_path = hf_hub_download(
            repo_id=self.REPO_ID,
            filename=self.WEIGHT_FILE,
        )
        self._model = YOLOv10(weights_path)

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
        return "cpu"

    def detect(self, image: Image.Image) -> list[LayoutBox]:
        if self._model is None:
            self.load()
        assert self._model is not None

        res = self._model.predict(
            image.convert("RGB"),
            imgsz=self.imgsz,
            conf=self.conf,
            device=self._resolve_device(),
            verbose=False,
        )
        if not res:
            return []

        first = res[0]
        names: dict[int, str] = getattr(first, "names", {})
        boxes_obj = getattr(first, "boxes", None)
        if boxes_obj is None:
            return []

        xyxy_list = boxes_obj.xyxy.cpu().tolist()
        conf_list = boxes_obj.conf.cpu().tolist()
        cls_list = boxes_obj.cls.cpu().tolist()

        layout_boxes: list[LayoutBox] = []
        for xyxy, conf, cls_id in zip(xyxy_list, conf_list, cls_list, strict=False):
            label = str(names.get(int(cls_id), f"class_{int(cls_id)}")).lower()
            bbox = BoundingBox(
                x0=int(round(xyxy[0])),
                y0=int(round(xyxy[1])),
                x1=int(round(xyxy[2])),
                y1=int(round(xyxy[3])),
            )
            layout_boxes.append(LayoutBox(label=label, bbox=bbox, confidence=float(conf)))

        # Sort in natural top-to-bottom, left-to-right reading order
        layout_boxes.sort(key=lambda b: (b.bbox.y0, b.bbox.x0))
        return layout_boxes

    def unload(self) -> None:
        self._model = None
