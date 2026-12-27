"""Tests for deterministic Turkish normalization, de-hyphenation, headers, and stitching."""

from __future__ import annotations

import unicodedata

from pdf2epub.turkish import (
    dehyphenate_turkish,
    normalize_turkish_text,
    stitch_cross_page_paragraphs,
    strip_running_headers_footers,
    tr_lower,
    tr_title,
    tr_upper,
)


def test_turkish_case_folding_and_nfc():
    assert tr_lower("İSTANBUL VE IĞDIR") == "istanbul ve ığdır"
    assert tr_upper("istanbul ve ığdır") == "İSTANBUL VE IĞDIR"
    assert tr_title("BİRİNCİ BÖLÜM: II. İSTANBUL") == "Birinci Bölüm: II. İstanbul"
    assert tr_title("IŞIK VE İZLER") == "Işık Ve İzler"

    decomposed = unicodedata.normalize("NFD", "çağdaş öğrenci şekli û î â")
    normalized = normalize_turkish_text(decomposed)
    assert unicodedata.is_normalized("NFC", normalized)
    assert normalized == "çağdaş öğrenci şekli û î â"


def test_dehyphenation_preserves_ranges_and_proper_compounds():
    sample = (
        "Bu kitap-\nlar çok eskiydi.\n"
        "İstanbul'-\ndan ayrıldık.\n"
        "Dönem 1923-\n1938 arasıdır.\n"
        "Türk-\nAlman ilişkileri incelendi.\n"
        "---"
    )
    out = dehyphenate_turkish(sample)
    assert "kitaplar çok eskiydi." in out
    assert "İstanbul'dan ayrıldık." in out
    assert "1923-\n1938" in out
    assert "Türk-\nAlman" in out
    assert "---" in out


def test_strip_running_headers_and_page_numbers():
    pages = [
        "İSTANBUL HATIRALARI\n\nBirinci sayfanın metni burada.\n\n1",
        "İSTANBUL HATIRALARI\n\nİkinci sayfanın metni burada.\n\n- 2 -",
        "İSTANBUL HATIRALARI\n\nÜçüncü sayfanın metni burada.\n\n3",
        "İSTANBUL HATIRALARI\n\nDördüncü sayfanın metni burada.\n\n4",
        "İSTANBUL HATIRALARI\n\nBeşinci sayfanın metni burada.\n\n5",
    ]
    cleaned, headers, footers = strip_running_headers_footers(pages)
    assert all("İSTANBUL HATIRALARI" not in c for c in cleaned)
    assert all(len(h) == 1 for h in headers)
    assert all(len(f) == 1 for f in footers)
    assert "Birinci sayfanın metni burada." in cleaned[0]


def test_stitch_cross_page_paragraphs():
    pages = [
        (1, "Güneş batarken şehrin bütün ışıkları\n\n[^1]: Birinci dipnot açıklaması."),
        (2, "yavaşça yanmaya başladı.\n\n# İkinci Bölüm\n\n— Merhaba, dedi."),
        (3, "devam etmemesi gereken satır."),
    ]
    stitched = stitch_cross_page_paragraphs(pages)
    assert "bütün ışıkları yavaşça yanmaya başladı." in stitched
    # Heading and dialogue break must not be stitched into previous paragraph
    assert "# İkinci Bölüm\n\n— Merhaba, dedi." in stitched
    # Previous block ends with '.', so page 3 stays separate
    assert "— Merhaba, dedi.\n\ndevam etmemesi gereken satır." in stitched
    assert "[^1]: Birinci dipnot açıklaması." in stitched
