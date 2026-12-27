"""Two-stage resumable per-book workspace with atomic Google Drive-safe writes."""

from __future__ import annotations

import json
import os
import re
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image

from pdf2epub.models import BookManifest, BookMetadata, PageOCRResult, utc_now_iso
from pdf2epub.preprocess import make_thumbnail


def slugify_name(name: str) -> str:
    """Create a filesystem-safe ASCII slug preserving Turkish letter transliteration."""
    trans = str.maketrans(
        {
            "ç": "c",
            "Ç": "c",
            "ğ": "g",
            "Ğ": "g",
            "ı": "i",
            "I": "i",
            "İ": "i",
            "ö": "o",
            "Ö": "o",
            "ş": "s",
            "Ş": "s",
            "ü": "u",
            "Ü": "u",
            "â": "a",
            "Â": "a",
            "î": "i",
            "Î": "i",
            "û": "u",
            "Û": "u",
        }
    )
    ascii_ish = name.translate(trans).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_ish).strip("-")
    return slug or "kitap"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


class BookWorkspace:
    """Manages a per-book checkpoint workspace designed for Google Drive."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.pages_dir = self.root_dir / "pages"
        self.figures_dir = self.root_dir / "figures"
        self.thumbnails_dir = self.root_dir / "thumbnails"
        self.manifest_path = self.root_dir / "manifest.json"
        self.qa_json_path = self.root_dir / "qa_report.json"
        self.qa_md_path = self.root_dir / "qa_report.md"
        self.review_html_path = self.root_dir / "review.html"

    def ensure_dirs(self) -> None:
        for d in (
            self.root_dir,
            self.pages_dir,
            self.figures_dir,
            self.thumbnails_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def page_json_path(self, page_index: int) -> Path:
        return self.pages_dir / f"page_{page_index:04d}.json"

    def page_md_path(self, page_index: int) -> Path:
        return self.pages_dir / f"page_{page_index:04d}.md"

    def thumbnail_path(self, page_index: int) -> Path:
        return self.thumbnails_dir / f"page_{page_index:04d}.jpg"

    def load_manifest(self) -> BookManifest | None:
        if not self.manifest_path.exists():
            return None
        return BookManifest.model_validate_json(
            self.manifest_path.read_text(encoding="utf-8")
        )

    def save_manifest(self, manifest: BookManifest) -> None:
        manifest.updated_at = utc_now_iso()
        atomic_write_text(
            self.manifest_path,
            manifest.model_dump_json(indent=2),
        )

    def load_or_init_manifest(
        self,
        book_slug: str,
        source_pdf: str,
        total_source_pages: int,
        backend: str,
        title: str,
        author: str = "Bilinmiyor",
        language: str = "tr",
    ) -> BookManifest:
        self.ensure_dirs()
        existing = self.load_manifest()
        if existing is not None:
            return existing

        ident = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'pdf2epub:{book_slug}:{title}')}"
        manifest = BookManifest(
            book_slug=book_slug,
            source_pdf=source_pdf,
            total_source_pages=total_source_pages,
            backend=backend,
            metadata=BookMetadata(
                title=title,
                author=author,
                language=language,
                identifier=ident,
            ),
        )
        self.save_manifest(manifest)
        return manifest

    def is_page_completed(self, page_index: int) -> bool:
        return (
            self.page_json_path(page_index).exists()
            and self.page_md_path(page_index).exists()
        )

    def completed_source_pages(self) -> set[int]:
        """Return set of 1-based source PDF pages already checkpointed."""
        done: set[int] = set()
        if not self.pages_dir.exists():
            return done
        for json_file in self.pages_dir.glob("page_*.json"):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                src = data.get("source_pdf_page")
                if isinstance(src, int):
                    done.add(src)
            except Exception:
                continue
        return done

    def save_page_result(
        self,
        result: PageOCRResult,
        thumbnail_source: Image.Image | None = None,
    ) -> None:
        self.ensure_dirs()
        atomic_write_text(
            self.page_json_path(result.page_index),
            result.model_dump_json(indent=2),
        )
        atomic_write_text(
            self.page_md_path(result.page_index),
            result.markdown,
        )
        if thumbnail_source is not None:
            thumb = make_thumbnail(thumbnail_source, max_px=700)
            buf = BytesIO()
            thumb.save(buf, format="JPEG", quality=80, optimize=True)
            atomic_write_bytes(self.thumbnail_path(result.page_index), buf.getvalue())

    def load_all_pages(self) -> list[PageOCRResult]:
        """Load all pages ordered by page_index; editable .md files override stored text."""
        if not self.pages_dir.exists():
            return []
        pages: list[PageOCRResult] = []
        for json_file in sorted(self.pages_dir.glob("page_*.json")):
            result = PageOCRResult.model_validate_json(
                json_file.read_text(encoding="utf-8")
            )
            md_file = self.page_md_path(result.page_index)
            if md_file.exists():
                result.markdown = md_file.read_text(encoding="utf-8")
            pages.append(result)
        pages.sort(key=lambda p: p.page_index)
        return pages
