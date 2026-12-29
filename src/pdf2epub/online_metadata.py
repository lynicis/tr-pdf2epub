"""Best-effort edition lookup from public book listings during EPUB assembly."""

from __future__ import annotations

import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime, timezone
from http.client import HTTPException
from io import BytesIO
from urllib.error import URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from bs4 import BeautifulSoup, Tag
from PIL import Image

from pdf2epub.models import BookMetadata, PageOCRResult

_KOBO = "www.kobo.com"
_GOODREADS = "www.goodreads.com"
_AMAZON = "www.amazon.com"
_AMAZON_TR = "www.amazon.com.tr"
_PAGE_HOSTS = frozenset({_KOBO, "kobo.com", _GOODREADS, _AMAZON, _AMAZON_TR})
_IMAGE_HOSTS = frozenset({
    "cdn.kobo.com", "i.gr-assets.com", "images.gr-assets.com", "m.media-amazon.com",
    "images-na.ssl-images-amazon.com",
})
_HTML_LIMIT = 5 * 1024 * 1024
_IMAGE_LIMIT = 8 * 1024 * 1024
_PRODUCT_PATHS = {
    _KOBO: re.compile(r"^(/[a-z]{2}/[a-z]{2}/ebook/[^/]+)"),
    _GOODREADS: re.compile(r"^(/book/show/[0-9]+)"),
    _AMAZON: re.compile(r"(/dp/[A-Z0-9]{10})(?:/|$)", re.I),
    _AMAZON_TR: re.compile(r"(/dp/[A-Z0-9]{10})(?:/|$)", re.I),
}
_ISBN_LABEL = re.compile(
    r"\bISBN(?:[ \t]*[-–]?[ \t]*1[03])?[ \t:：-]*"
    r"([0-9](?:[ \t\u00a0‐‑–-]*[0-9Xx]){9,12})(?!\w)", re.I,
)
_MONTHS = {
    name: month
    for month, names in enumerate((
        ("january", "ocak"), ("february", "subat"), ("march", "mart"), ("april", "nisan"),
        ("may", "mayis"), ("june", "haziran"), ("july", "temmuz"), ("august", "agustos"),
        ("september", "eylul"), ("october", "ekim"), ("november", "kasim"), ("december", "aralik"),
    ), 1)
    for name in names
}


@dataclass(frozen=True)
class OnlineBook:
    title: str
    author: str
    url: str
    isbn: str = ""
    publisher: str = ""
    publication_date: str = ""
    cover_url: str = ""


def _host(url: str) -> str | None:
    try:
        parts = urlsplit(url)
        return parts.hostname if (
            parts.scheme == "https" and parts.username is None and parts.port in (None, 443)
        ) else None
    except ValueError:
        return None


class _PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed = _IMAGE_HOSTS if _host(req.full_url) in _IMAGE_HOSTS else _PAGE_HOSTS
        if _host(newurl) not in allowed:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = build_opener(_PublicRedirect())


def _get(url: str, *, max_bytes: int) -> bytes:
    if _host(url) not in (_IMAGE_HOSTS if max_bytes == _IMAGE_LIMIT else _PAGE_HOSTS):
        raise URLError("unexpected book listing host")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; pdf2epub)"})
    with _OPENER.open(request, timeout=4) as response:
        data = response.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise URLError("response too large")
        return data


def _soup(url: str) -> BeautifulSoup | None:
    try:
        return BeautifulSoup(_get(url, max_bytes=_HTML_LIMIT), "html.parser")
    except (OSError, HTTPException, ValueError):
        return None


def _text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", value[:1024])
    return " ".join(value.split())


def _key(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def _isbn(value: str) -> str:
    code = re.sub(r"[\s‐‑–-]", "", value).upper().removeprefix("URN:ISBN:")
    if re.fullmatch(r"[0-9]{9}[0-9X]", code):
        check = 10 if code[-1] == "X" else int(code[-1])
        if (sum((10 - i) * int(d) for i, d in enumerate(code[:9])) + check) % 11:
            return ""
        code = "978" + code[:9]
        return code + str(-sum(int(d) * (1 + 2 * (i % 2)) for i, d in enumerate(code)) % 10)
    if re.fullmatch(r"97[89][0-9]{10}", code) and not sum(
        int(d) * (1 + 2 * (i % 2)) for i, d in enumerate(code)
    ) % 10:
        return code
    return ""


def _lookup_isbns(metadata: BookMetadata, pages: list[PageOCRResult]) -> set[str]:
    if isbn := _isbn(metadata.identifier):
        return {isbn}
    return {
        isbn for page in pages[:5]
        for match in _ISBN_LABEL.finditer(page.markdown.replace("*", ""))
        if (isbn := _isbn(match[1]))
    }


def _publication_date(value: str) -> str:
    if match := re.fullmatch(r"([0-9]{4})(?:-([0-9]{2})-([0-9]{2})(?:T.*)?)?", value):
        if not match[2]:
            return match[1] if match[1] != "0000" else ""
        year, month, day = map(int, match.groups())
    else:
        parts = _key(value).split()
        if len(parts) != 3 or not parts[2].isdigit():
            return ""
        first, second, year_text = parts
        month_text, day_text = (second, first) if first.isdigit() else (first, second)
        if month_text not in _MONTHS or not day_text.isdigit():
            return ""
        year, month, day = int(year_text), _MONTHS[month_text], int(day_text)
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return ""


def _select_text(node: Tag, selector: str) -> str:
    child = node.select_one(selector)
    return _text(child.get_text(" ", strip=True)) if child else ""


def _listing_fields(soup: BeautifulSoup, selector: str) -> dict[str, str]:
    fields = {}
    for row in soup.select(selector):
        label = row.select_one(".a-text-bold, span")
        if label and (value := label.find_next_sibling()):
            fields[_key(_text(label.get_text(" ", strip=True)))] = _text(value.get_text(" ", strip=True))
    return fields


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _json_tag(tag: Tag | None) -> dict:
    try:
        return _object(json.loads(tag.get_text())) if tag else {}
    except (ValueError, RecursionError):
        return {}


def _goodreads_book(soup: BeautifulSoup, url: str) -> OnlineBook | None:
    book = next((
        data for tag in soup.select('script[type="application/ld+json"]')
        if (data := _json_tag(tag)).get("@type") == "Book"
    ), None)
    if book is None:
        return None
    authors = book.get("author")
    author = _text(_object(authors[0] if isinstance(authors, list) and authors else authors).get("name"))
    props = _object(_json_tag(soup.select_one("#__NEXT_DATA__")).get("props"))
    state = _object(_object(props.get("pageProps")).get("apolloState"))
    legacy_id = url.rsplit("/", 1)[-1]
    ref = _text(_object(_object(state.get("ROOT_QUERY")).get(
        f'getBookByLegacyId({{"legacyId":"{legacy_id}"}})',
    )).get("__ref"))
    details = _object(_object(state.get(ref)).get("details"))
    published = _publication_date(_text(book.get("datePublished")))
    if not published and isinstance((timestamp := details.get("publicationTime")), int):
        with suppress(OverflowError, OSError, ValueError):
            published = datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc).date().isoformat()
    publisher = book.get("publisher")
    return OnlineBook(
        title=_text(book.get("name")), author=author, url=url,
        isbn=_isbn(_text(details.get("isbn13"))) or _isbn(_text(book.get("isbn")))
        or _isbn(_text(details.get("isbn"))),
        publisher=_text(details.get("publisher")) or _text(_object(publisher).get("name") or publisher),
        publication_date=published, cover_url=_text(book.get("image")),
    )


def _read_book(soup: BeautifulSoup, url: str) -> OnlineBook | None:
    host = _host(url)
    if host == _GOODREADS:
        return _goodreads_book(soup, url)
    if host == _KOBO:
        title = _select_text(soup, '[data-testid="book-title"]')
        author = _select_text(soup, '[data-testid="book-metadata-details"] a[href*="/author/"]')
        cover = soup.select_one('[data-testid="book-metadata-details"] img[data-testid="cover"]')
        fields = _listing_fields(soup, '[data-testid="product-detail-book-about-details"] li')
        return OnlineBook(
            title, author, url, _isbn(fields.get("isbn", "")), fields.get("publisher", ""),
            _publication_date(fields.get("release date", "")), _text(cover.get("src")) if cover else "",
        )
    title = _select_text(soup, "#productTitle")
    author = _select_text(soup, "#bylineInfo .author a")
    cover = soup.select_one("#landingImage")
    fields = _listing_fields(soup, "#detailBullets_feature_div li .a-list-item")
    return OnlineBook(
        title, author, url, _isbn(fields.get("isbn 13", "")) or _isbn(fields.get("isbn 10", "")),
        fields.get("publisher") or fields.get("yayinci", ""),
        _publication_date(fields.get("publication date") or fields.get("yayinlanma tarihi", "")),
        _text(cover.get("data-old-hires") or cover.get("src")) if cover else "",
    )


def _product_urls(soup: BeautifulSoup, host: str, title: str) -> list[str]:
    links: dict[str, bool] = {}
    for link in soup.select("a[href]"):
        try:
            url = urljoin(f"https://{host}/", str(link["href"]))
            domain = _host(url)
            if domain != host and not (host == _KOBO and domain == "kobo.com"):
                continue
            match = _PRODUCT_PATHS[host].search(urlsplit(url).path)
        except ValueError:
            continue
        if match:
            product = f"https://{host}{match[1]}"
            links[product] = links.get(product, False) or _key(link.get_text(" ", strip=True)) == title
    return sorted(links, key=links.__getitem__, reverse=True)[:4]


def _search_provider(host: str, path: str, query: dict[str, str], title: str) -> list[OnlineBook]:
    if (search := _soup(f"https://{host}{path}?{urlencode(query)}")) is None:
        return []
    matches = []
    for url in _product_urls(search, host, title):
        if (page := _soup(url)) is not None and (book := _read_book(page, url)) and book.title:
            matches.append(book)
    return matches


def _download_cover(url: str) -> bytes | None:
    if not url or _host(url) not in _IMAGE_HOSTS:
        return None
    try:
        raw = _get(url, max_bytes=_IMAGE_LIMIT)
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 20_000_000:
                return None
            image.thumbnail((1600, 1600))
            output = BytesIO()
            image.convert("RGB").save(output, format="JPEG", quality=88)
            return output.getvalue()
    except (OSError, HTTPException, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def fetch_book_metadata(
    metadata: BookMetadata, pages: list[PageOCRResult], *, fetch_cover: bool,
) -> tuple[OnlineBook, bytes | None] | None:
    isbns = _lookup_isbns(metadata, pages)
    if len(isbns) > 1:
        return None
    isbn = next(iter(isbns), "")
    title, author = _key(metadata.title), _key(metadata.author)
    if not isbn and (not title or not author or author == "bilinmiyor"):
        return None

    query = isbn or f"{metadata.title} {metadata.author}"
    turkish = metadata.language.lower().split("-")[0] == "tr"
    providers = (
        (_KOBO, "/tr/en/search" if turkish else "/us/en/search", {"query": query}),
        (_AMAZON_TR if turkish else _AMAZON, "/s", {"k": query, "i": "stripbooks"}),
        (_GOODREADS, "/search", {"q": query}),
    )
    with ThreadPoolExecutor(max_workers=len(providers)) as pool:
        searches = [pool.submit(_search_provider, host, path, params, title) for host, path, params in providers]
        matches = [
            book for search in searches for book in search.result()
            if (book.isbn == isbn if isbn else (_key(book.title), _key(book.author)) == (title, author))
        ]
    editions = {book.isbn or book.url for book in matches}
    if len(editions) != 1:
        return None
    matches.sort(key=lambda book: bool(book.publisher) + bool(book.publication_date), reverse=True)
    cover = None
    if fetch_cover:
        for url in dict.fromkeys(book.cover_url for book in matches):
            if cover := _download_cover(url):
                break
    return matches[0], cover
