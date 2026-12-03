"""Webpage reader tool for extracting clean text content from URLs."""

import asyncio
import html
from html.parser import HTMLParser
import re
from typing import (
    Any,
    Optional,
    override,
)
from urllib.parse import urlparse

import httpx
from langchain_core.tools import tool
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.core.langgraph.failure_injector import (
    FailureInjectionError,
    FailureInjector,
)
from app.core.logging import logger
from app.core.metrics import research_tool_calls_total
from app.schemas.research_state import FailureInjectionConfig

_SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "template",
        "nav",
        "header",
        "footer",
        "aside",
    }
)

_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "tr",
        "br",
        "hr",
        "pre",
        "blockquote",
        "dt",
        "dd",
        "figcaption",
    }
)

_RAW_TEXT_CONTENT_TYPES = frozenset(
    {
        "text/plain",
        "text/markdown",
        "text/csv",
        "application/json",
        "application/xml",
        "text/xml",
    }
)


class _PageTextExtractor(HTMLParser):
    """HTML parser that extracts readable text and title while skipping boilerplate tags."""

    def __init__(self) -> None:
        """Initialize HTML parser state and text buffers."""
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._main_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._all_chunks: list[str] = []
        self._main_chunks: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        """Track skipped boilerplate tags, main content regions, and block breaks."""
        lower = tag.lower()
        if lower == "title" and self._skip_depth == 0:
            self._in_title = True
        if lower in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lower in ("main", "article"):
            self._main_depth += 1
        if lower in _BLOCK_TAGS:
            self._append_text("\n")
        elif lower in ("td", "th"):
            self._append_text(" ")

    @override
    def handle_endtag(self, tag: str) -> None:
        """Close skipped tags, main content regions, and block elements."""
        lower = tag.lower()
        if lower == "title":
            self._in_title = False
        if lower in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lower in _BLOCK_TAGS:
            self._append_text("\n")
        if lower in ("main", "article") and self._main_depth > 0:
            self._main_depth -= 1

    @override
    def handle_data(self, data: str) -> None:
        """Collect title and visible body text chunks."""
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth > 0:
            return
        self._append_text(data)

    def _append_text(self, text: str) -> None:
        self._all_chunks.append(text)
        if self._main_depth > 0:
            self._main_chunks.append(text)

    def get_title(self, fallback: str) -> str:
        """Return normalized page title or fallback string."""
        raw_title = html.unescape("".join(self.title_parts))
        cleaned = re.sub(r"\s+", " ", raw_title).strip()
        return cleaned or fallback

    def get_clean_text(self) -> str:
        """Return extracted main/article text when substantial, else full page text."""
        main_text = _normalize_text("".join(self._main_chunks))
        if len(main_text) >= 200:
            return main_text
        return _normalize_text("".join(self._all_chunks))


def _normalize_text(raw: str) -> str:
    """Normalize horizontal whitespace while preserving paragraph line breaks."""
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in raw.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _clean_html_content(html_text: str) -> str:
    """Extract clean readable text from raw HTML using the stdlib HTMLParser."""
    parser = _PageTextExtractor()
    parser.feed(html_text)
    parser.close()
    return parser.get_clean_text()


def _extract_html_data(html_text: str, url: str, max_length: int) -> tuple[str, str]:
    """Parse title and clean body text from HTML, truncating to max_length."""
    parser = _PageTextExtractor()
    parser.feed(html_text)
    parser.close()
    title = parser.get_title(fallback=url)
    text = parser.get_clean_text()
    if len(text) > max_length:
        text = text[:max_length] + " ... [Truncated]"
    return title, text


def _should_retry_web_error(exc: BaseException) -> bool:
    """Do not retry client errors, invalid URLs/content-types, or injected failures."""
    if isinstance(exc, (FailureInjectionError, ValueError)):
        return False
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code in (400, 401, 403, 404, 410):
            return False
    return True


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=6),
    retry=retry_if_exception(_should_retry_web_error),
    reraise=True,
)
async def _fetch_url(url: str, max_length: int) -> dict[str, Any]:
    """Fetch and parse clean text from a web page."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid URL: {url}")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.9",
    }

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()

    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type in _RAW_TEXT_CONTENT_TYPES:
        title = url
        text = response.text.strip()
        if len(text) > max_length:
            text = text[:max_length] + " ... [Truncated]"
    elif content_type in ("text/html", "application/xhtml+xml", ""):
        title, text = _extract_html_data(response.text, url, max_length)
    else:
        raise ValueError(f"Unsupported content-type '{content_type}' for URL: {url}")

    return {
        "url": str(response.url),
        "title": title,
        "content": text,
        "status_code": response.status_code,
    }


async def fetch_webpage_content(
    url: str,
    max_length: int = 8000,
    failure_config: Optional[FailureInjectionConfig] = None,
) -> dict[str, Any]:
    """Fetch and extract clean text from a target web URL.

    Args:
        url: The URL to read.
        max_length: Maximum length of extracted text snippet.
        failure_config: Optional failure injection configuration.

    Returns:
        Dictionary containing url, title, content, status_code.
    """
    logger.info("webpage_fetch_started", url=url, max_length=max_length)

    async def _run() -> dict[str, Any]:
        return await _fetch_url(url, max_length)

    try:
        result = await FailureInjector.maybe_intercept_tool("fetch_webpage", failure_config, _run)
        logger.info(
            "webpage_fetch_completed",
            url=url,
            content_length=len(result.get("content", "")) if isinstance(result, dict) else 0,
        )
        return result
    except Exception as e:
        logger.exception("webpage_fetch_failed", url=url, error=str(e))
        raise


async def fetch_multiple_webpages(
    urls: list[str] | str,
    max_length: int = 6000,
    failure_config: Optional[FailureInjectionConfig] = None,
) -> list[dict[str, Any]]:
    """Fetch and extract clean text concurrently from one or more URLs.

    Args:
        urls: A list of URLs (or single URL string) to scrape.
        max_length: Maximum character length per scraped page.
        failure_config: Optional failure injection configuration.

    Returns:
        List of result dictionaries per URL, including error details for failed URLs.
    """
    raw_urls = [urls] if isinstance(urls, str) else list(urls)
    unique_urls: list[str] = []
    seen: set[str] = set()
    for raw in raw_urls:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_urls.append(cleaned)

    if not unique_urls:
        return []

    raw_results = await asyncio.gather(
        *[
            fetch_webpage_content(url=u, max_length=max_length, failure_config=failure_config)
            for u in unique_urls
        ],
        return_exceptions=True,
    )

    outputs: list[dict[str, Any]] = []
    for url, res in zip(unique_urls, raw_results, strict=True):
        if isinstance(res, BaseException):
            outputs.append({"url": url, "error": str(res)})
        elif not isinstance(res, dict) or not res:
            outputs.append({"url": url, "error": "Empty response fetching webpage. Please retry once if transient."})
        elif "error" in res:
            outputs.append({"url": url, "error": str(res["error"])})
        else:
            outputs.append(res)
    return outputs


@tool("fetch_webpage")
async def fetch_webpage_tool(urls: list[str]) -> str:
    """Fetch and parse clean text concurrently from a list of target web URLs.

    Args:
        urls: A list of web URLs to inspect and read.

    Returns:
        Cleaned text content for each requested webpage.
    """
    try:
        pages = await fetch_multiple_webpages(urls=urls, max_length=6000)
        if not pages:
            research_tool_calls_total.labels(tool="fetch_webpage", status="error").inc()
            return "No valid URLs provided."

        success_count = sum(1 for p in pages if "error" not in p)
        status_label = "success" if success_count > 0 else "error"
        research_tool_calls_total.labels(tool="fetch_webpage", status=status_label).inc()

        blocks: list[str] = []
        for idx, page in enumerate(pages, start=1):
            page_url = page.get("url", "")
            if "error" in page:
                blocks.append(f"[{idx}] URL: {page_url}\nError fetching webpage: {page['error']}")
            else:
                title = page.get("title", "")
                content = page.get("content", "")
                blocks.append(f"[{idx}] Title: {title}\nURL: {page_url}\n\nContent:\n{content}")

        return "\n\n---\n\n".join(blocks)
    except Exception as e:
        research_tool_calls_total.labels(tool="fetch_webpage", status="error").inc()
        return f"Error fetching webpages: {str(e)}"


