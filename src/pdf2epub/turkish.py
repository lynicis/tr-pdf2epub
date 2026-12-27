"""Deterministic Turkish text normalization, de-hyphenation, and page stitching."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_TR_LOWER_MAP = str.maketrans({"İ": "i", "I": "ı"})
_TR_UPPER_MAP = str.maketrans({"i": "İ", "ı": "I"})

_ROMAN_NUMERAL_RE = re.compile(
    r"^(?:M{0,3})(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$",
    re.IGNORECASE,
)

# Standalone page number lines like "42", "- 42 -", "— 12 —", "iv", "[12]"
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*[-—–\[\(]*\s*(?:\d{1,4}|[ivxlcdm]{1,7})\s*[-—–\]\)]*\s*$",
    re.IGNORECASE,
)

# Turkish word-break hyphenation across lines:
# e.g., "kitap-\nlar", "İstanbul'-\ndan", "değil-\ndir"
_LINE_HYPHEN_RE = re.compile(
    r"([^\s\d\-]+(?:['’]))-\n([^\s\d\-]+)|([^\s\d\-]+)-\n([a-zçğıöşüâîû][^\s]*)"
)

_TERMINAL_PUNCT = (".", "!", "?", ":", "…", '"', "»", "”", ")")
_NON_PROSE_START_RE = re.compile(
    r"^(?:#{1,6}\s|!\[|\[\^[^]]+\]:|[-*+]\s|\d+[.)]\s|>\s|---|[—–-]\s|\|)"
)
_FOOTNOTE_DEF_START_RE = re.compile(r"^\[\^([^]]+)\]:\s*(.*)$")


def tr_lower(text: str) -> str:
    """Turkish-safe lowercase (İ->i, I->ı) with Unicode NFC."""
    return unicodedata.normalize("NFC", text.translate(_TR_LOWER_MAP).lower())


def tr_upper(text: str) -> str:
    """Turkish-safe uppercase (i->İ, ı->I) with Unicode NFC."""
    return unicodedata.normalize("NFC", text.translate(_TR_UPPER_MAP).upper())


def tr_title(text: str) -> str:
    """Turkish-safe title case while preserving Roman numerals."""
    words = text.split()
    result: list[str] = []
    for word in words:
        core = word.strip(".,:;!?()[]{}\"'«»“”")
        if core and len(core) <= 6 and _ROMAN_NUMERAL_RE.match(core) and core.upper() == core:
            result.append(word)
            continue
        lowered = tr_lower(word)
        if not lowered:
            result.append(word)
            continue
        # Capitalize first alphabetic character
        chars = list(lowered)
        for i, ch in enumerate(chars):
            if ch.isalpha():
                chars[i] = tr_upper(ch)
                break
        result.append("".join(chars))
    return " ".join(result)


def normalize_turkish_text(text: str) -> str:
    """Apply deterministic NFC and whitespace/artifact cleanup."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    # Remove invisible soft hyphens and zero-width characters
    out = out.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    # Replace non-breaking spaces with regular spaces
    out = out.replace("\u00a0", " ")
    # Collapse trailing spaces on lines and 3+ blank lines
    out = "\n".join(ln.rstrip() for ln in out.split("\n"))
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def dehyphenate_turkish(text: str) -> str:
    """Join line-break hyphenations while preserving numeric ranges and proper compounds.

    Examples:
      - "kitap-\\nlar" -> "kitaplar"
      - "İstanbul'-\\ndan" -> "İstanbul'dan"
      - "1923-\\n1938" -> "1923-1938" (preserved)
      - "Türk-\\nAlman" -> "Türk-Alman" (preserved)
    """
    if not text:
        return ""

    def repl(match: re.Match[str]) -> str:
        if match.group(1) is not None and match.group(2) is not None:
            # Apostrophe suffix split like İstanbul'-\ndan
            return f"{match.group(1)}{match.group(2)}"
        left = match.group(3)
        right = match.group(4)
        # Skip Markdown horizontal rules or list separators
        if left.startswith("-") or right.startswith("-"):
            return match.group(0)
        return f"{left}{right}"

    # Apply repeatedly in case of back-to-back hyphenated lines
    prev = None
    cur = text
    while cur != prev:
        prev = cur
        cur = _LINE_HYPHEN_RE.sub(repl, cur)
    return cur


def _normalize_header_key(line: str) -> str:
    stripped = re.sub(r"\d+", "#", line.strip())
    stripped = re.sub(r"\s+", " ", stripped)
    return tr_lower(stripped).strip(" -—–|·•")


def _is_standalone_page_number(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 16:
        return False
    if s.startswith("#") or s.startswith("![") or s.startswith("[^"):
        return False
    if _PAGE_NUMBER_LINE_RE.match(s):
        # Avoid stripping short single letters like "I" only if not clearly numeric/roman page num
        core = re.sub(r"[\s\-—–\[\]()]", "", s)
        if core.isdigit():
            return 1 <= int(core) <= 9999
        return bool(_ROMAN_NUMERAL_RE.match(core)) and len(core) >= 1 and core.lower() != "a"
    return False


def strip_running_headers_footers(
    pages_md: list[str],
) -> tuple[list[str], list[list[str]], list[list[str]]]:
    """Strip standalone page numbers and repeated running headers/footers across pages."""
    if not pages_md:
        return [], [], []

    split_pages: list[list[str]] = [
        [ln for ln in p.splitlines()] for p in pages_md
    ]

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    for lines in split_pages:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if not non_empty:
            continue
        top = non_empty[0]
        bottom = non_empty[-1]
        if not top.startswith("![") and not top.startswith("[^") and not _is_standalone_page_number(top):
            key_top = _normalize_header_key(top)
            if 2 <= len(key_top) <= 90:
                top_counts[key_top] += 1
        if len(non_empty) > 1 and not bottom.startswith("![") and not bottom.startswith("[^") and not _is_standalone_page_number(bottom):
            key_bot = _normalize_header_key(bottom)
            if 2 <= len(key_bot) <= 90:
                bottom_counts[key_bot] += 1

    n_pages = len(pages_md)
    threshold = max(3, int(n_pages * 0.25)) if n_pages >= 4 else 999999
    repeated_headers = {k for k, v in top_counts.items() if v >= threshold}
    repeated_footers = {k for k, v in bottom_counts.items() if v >= threshold}

    cleaned_pages: list[str] = []
    removed_headers_per_page: list[list[str]] = []
    removed_footers_per_page: list[list[str]] = []

    for lines in split_pages:
        removed_h: list[str] = []
        removed_f: list[str] = []
        work = list(lines)

        # Strip leading empty lines first while inspecting top
        while work and not work[0].strip():
            work.pop(0)
        while work and (
            _is_standalone_page_number(work[0])
            or (
                not work[0].strip().startswith("![")
                and _normalize_header_key(work[0]) in repeated_headers
            )
        ):
            removed_h.append(work.pop(0).strip())
            while work and not work[0].strip():
                work.pop(0)

        # Strip trailing empty lines & bottom page numbers / repeated footers
        while work and not work[-1].strip():
            work.pop()
        while work and (
            _is_standalone_page_number(work[-1])
            or (
                not work[-1].strip().startswith("![")
                and not work[-1].strip().startswith("[^")
                and _normalize_header_key(work[-1]) in repeated_footers
            )
        ):
            removed_f.append(work.pop().strip())
            while work and not work[-1].strip():
                work.pop()

        cleaned_pages.append("\n".join(work).strip())
        removed_headers_per_page.append(removed_h)
        removed_footers_per_page.append(removed_f)

    return cleaned_pages, removed_headers_per_page, removed_footers_per_page


def _split_body_and_footnotes(page_md: str) -> tuple[list[str], list[str]]:
    """Separate body paragraphs from bottom-of-page [^n]: footnote definitions."""
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", page_md.strip()) if b.strip()]
    body: list[str] = []
    footnotes: list[str] = []
    for block in raw_blocks:
        lines = block.splitlines()
        if lines and _FOOTNOTE_DEF_START_RE.match(lines[0]):
            footnotes.append(block)
        else:
            # Handle inline footnote lines attached to end of a block
            body_lines: list[str] = []
            fn_lines: list[str] = []
            in_fn = False
            for ln in lines:
                if _FOOTNOTE_DEF_START_RE.match(ln):
                    in_fn = True
                    fn_lines.append(ln)
                elif in_fn:
                    fn_lines.append(ln)
                else:
                    body_lines.append(ln)
            if body_lines:
                body.append("\n".join(body_lines).strip())
            if fn_lines:
                footnotes.append("\n".join(fn_lines).strip())
    return body, footnotes


def _ends_with_terminal_punct(block: str) -> bool:
    stripped = block.rstrip()
    if not stripped:
        return True
    if _NON_PROSE_START_RE.match(stripped):
        return True
    return stripped.endswith(_TERMINAL_PUNCT)


def _is_stitchable_start(block: str) -> bool:
    stripped = block.lstrip()
    if not stripped:
        return False
    return not bool(_NON_PROSE_START_RE.match(stripped))


def stitch_cross_page_paragraphs(pages: list[tuple[int, str]]) -> str:
    """Stitch prose paragraphs split across page boundaries while keeping footnotes intact."""
    merged_body: list[str] = []
    all_footnotes: list[str] = []

    for _page_idx, page_md in pages:
        normalized = dehyphenate_turkish(normalize_turkish_text(page_md))
        if not normalized:
            continue
        body_blocks, fn_blocks = _split_body_and_footnotes(normalized)
        all_footnotes.extend(fn_blocks)

        if not body_blocks:
            continue

        if (
            merged_body
            and not _ends_with_terminal_punct(merged_body[-1])
            and _is_stitchable_start(body_blocks[0])
        ):
            prev = merged_body[-1].rstrip()
            nxt = body_blocks[0].lstrip()
            if prev.endswith("-") and not prev.endswith("--") and nxt and nxt[0].islower():
                merged_body[-1] = prev[:-1] + nxt
            else:
                merged_body[-1] = f"{prev} {nxt}"
            merged_body.extend(body_blocks[1:])
        else:
            merged_body.extend(body_blocks)

    parts = merged_body + all_footnotes
    return "\n\n".join(p for p in parts if p.strip()).strip()
