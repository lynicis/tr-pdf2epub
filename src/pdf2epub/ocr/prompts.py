"""Prompt templates for Turkish book OCR backends."""

from __future__ import annotations

QWEN3_TURKISH_OCR_PROMPT = """Bu kitap sayfasındaki metni eksiksiz ve birebir Latin harfli Türkçe olarak Markdown biçiminde yaz.

Kurallar:
- Yalnızca Latin alfabesi ve Türkçe karakterleri (ç, ğ, ı, İ, ö, ş, ü, â, î, û) kullan; Kiril, Yunanca veya başka alfabelerden benzer görünümlü harf karıştırma.
- Tüm noktalama işaretlerini, kesme işaretlerini, italikleri (`*...*`), diyalog çizgilerini (—) ve eski/edebi yazım biçimlerini olduğu gibi koru. Özetleme, modernleştirme veya kelime ekleme/çıkarma yapma.
- Bölüm ve alt başlıkları `#` veya `##` ile işaretle.
- Paragrafları boş satırla ayır. Satır sonu tirelemelerini (örn. "kitap-\\nlar") doğal akışta yaz.
- Yalnızca tekrar eden sayfa üst bilgisi (running header), alt bilgisi ve tek başına duran sayfa numaralarını ÇIKTIYA DAHİL ETME. Mektup başlangıcı veya metin içindeki tarih, yer ve hitap satırlarını (örn. "2 Haziran 2012") KORU.
- Dipnotu YALNIZCA sayfada gerçekten basılı bir dipnot varsa `[^1]` ve sayfa sonunda `[^1]: dipnot metni` biçiminde yaz. Sayfada dipnot yoksa kesinlikle `[^1]:` oluşturma.
- Kendi açıklamanı, notunu, "bu metin orijinal sayfadan alındı" gibi yorumları veya ```markdown kod bloğu işaretlerini ASLA ekleme."""

QWEN3_FIGURE_ADDENDUM = """

Bu sayfada {count} adet işaretli görsel/şekil kutusu bulunuyor ({labels}).
- Her görseli, okuma sırasındaki TAM yerinde tek başına kendi satırına şu etiketle yaz: {labels}.
- Görselin hemen altında veya üstünde bir altyazı (caption) varsa onu da koru.
- Kırmızı etiket yazılarını metin olarak kopyalama; yalnızca `[FIGURE_N]` yer tutucusunu kullan."""


def build_qwen3_prompt(num_figures: int) -> str:
    if num_figures <= 0:
        return QWEN3_TURKISH_OCR_PROMPT
    labels = ", ".join(f"[FIGURE_{i}]" for i in range(1, num_figures + 1))
    return QWEN3_TURKISH_OCR_PROMPT + QWEN3_FIGURE_ADDENDUM.format(
        count=num_figures, labels=labels
    )


CHANDRA_FALLBACK_LAYOUT_PROMPT = """OCR this image to HTML, arranged as layout blocks. Each layout block should be a div with the data-bbox attribute representing the bounding box of the block in [x0, y0, x1, y1] format (normalized 0-1000) and the data-label attribute representing the label of the block (e.g., text, title, section-header, page-header, page-footer, footnote, image, caption, list-item, table). Preserve all Turkish characters (ç, ğ, ı, İ, ö, ş, ü, â, î, û) verbatim."""


def get_chandra_layout_prompt() -> str:
    """Use chandra.prompts.OCR_LAYOUT_PROMPT when installed, else fallback."""
    try:
        from chandra.prompts import OCR_LAYOUT_PROMPT  # type: ignore[import-not-found]

        if isinstance(OCR_LAYOUT_PROMPT, str) and OCR_LAYOUT_PROMPT.strip():
            return OCR_LAYOUT_PROMPT
    except Exception:
        pass
    return CHANDRA_FALLBACK_LAYOUT_PROMPT
