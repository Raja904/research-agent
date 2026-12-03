"""Web search tool supporting multi-query concurrent search via Serper and DuckDuckGo."""

import asyncio
from typing import (
    Any,
    Optional,
)

import httpx
from langchain_core.tools import tool
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS  # pyright: ignore[reportMissingImports]

from app.core.config import settings
from app.core.langgraph.failure_injector import (
    FailureInjectionError,
    FailureInjector,
)
from app.core.logging import logger
from app.core.metrics import research_tool_calls_total
from app.schemas.research_state import FailureInjectionConfig


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=6),
    retry=retry_if_not_exception_type(FailureInjectionError),
    reraise=True,
)
async def _execute_serper_search(query: str, num_results: int = 5) -> list[dict[str, Any]]:
    """Execute search via Serper API."""
    url = "https://google.serper.dev/search"
    headers = {
        "X-API-KEY": settings.SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {"q": query, "num": num_results}

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    results: list[dict[str, Any]] = []
    for item in data.get("organic", [])[:num_results]:
        results.append(
            {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            }
        )
    return results


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=6),
    retry=retry_if_not_exception_type(FailureInjectionError),
    reraise=True,
)
async def _execute_duckduckgo_search(query: str, num_results: int = 5) -> list[dict[str, Any]]:
    """Execute search via DuckDuckGo as reliable fallback."""
    loop = asyncio.get_running_loop()

    def _sync_search() -> list[dict[str, Any]]:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=num_results) or [])
            return [
                {
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
                for r in raw
            ]

    return await loop.run_in_executor(None, _sync_search)


async def _search_single_query(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Execute a single query with Serper or DuckDuckGo fallback."""
    if settings.SERPER_API_KEY:
        try:
            return await _execute_serper_search(query, max_results)
        except FailureInjectionError:
            raise
        except Exception as e:
            logger.warning("serper_search_failed_falling_back_to_ddg", error=str(e), query=query)
            return await _execute_duckduckgo_search(query, max_results)
    return await _execute_duckduckgo_search(query, max_results)


def _select_results(
    capped_queries: list[str],
    nested_results: list[list[dict[str, Any]] | BaseException],
    max_results_per_query: int,
    max_total_results: Optional[int],
) -> list[dict[str, Any]]:
    """Collect results across every query, using round-robin if a global cap is set."""
    per_query_clean: list[list[dict[str, Any]]] = []
    for query, sublist in zip(capped_queries, nested_results, strict=True):
        if isinstance(sublist, BaseException):
            logger.warning("subquery_search_failed", query=query, error=str(sublist))
            per_query_clean.append([])
            continue

        local_seen: set[str] = set()
        query_items: list[dict[str, Any]] = []
        for item in sublist:
            url = str(item.get("url", "")).strip()
            if url and url not in local_seen:
                local_seen.add(url)
                query_items.append({**item, "query": query})
                if len(query_items) >= max_results_per_query:
                    break
        per_query_clean.append(query_items)

    if max_total_results is None:
        return [item for query_items in per_query_clean for item in query_items]

    # Round-robin across queries so every query is represented within max_total_results
    deduped_results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    max_depth = max((len(q_items) for q_items in per_query_clean), default=0)
    for idx in range(max_depth):
        for query_items in per_query_clean:
            if idx >= len(query_items):
                continue
            item = query_items[idx]
            url = str(item.get("url", "")).strip()
            if url and url not in seen_urls:
                seen_urls.add(url)
                deduped_results.append(item)
                if len(deduped_results) >= max_total_results:
                    return deduped_results

    return deduped_results


async def execute_web_search(
    queries: list[str] | str,
    max_total_results: Optional[int] = None,
    max_results_per_query: int = 5,
    failure_config: Optional[FailureInjectionConfig] = None,
) -> list[dict[str, Any]]:
    """Execute up to 3 web search queries concurrently and return results for every query.

    Args:
        queries: List of search query strings (max 3) or single query string.
        max_total_results: Optional global cap across all queries (round-robin if set).
        max_results_per_query: Maximum results to return per query (default 5).
        failure_config: Optional failure injection configuration.

    Returns:
        List of dictionaries containing query, title, url, snippet.
    """
    if isinstance(queries, str):
        query_list = [queries]
    else:
        query_list = list(queries)

    # Agent can send at max 3 non-empty queries in form of list
    capped_queries = [q.strip() for q in query_list if isinstance(q, str) and q.strip()][:3]
    if not capped_queries:
        return []

    logger.info("web_search_started", query_count=len(capped_queries), queries=capped_queries)

    async def _run() -> list[dict[str, Any]]:
        nested_results = await asyncio.gather(
            *[_search_single_query(q, max_results=max_results_per_query) for q in capped_queries],
            return_exceptions=True,
        )
        return _select_results(
            capped_queries=capped_queries,
            nested_results=nested_results,
            max_results_per_query=max_results_per_query,
            max_total_results=max_total_results,
        )

    try:
        results = await FailureInjector.maybe_intercept_tool("web_search", failure_config, _run)
        if isinstance(results, dict):
            raise FailureInjectionError(str(results.get("error", "Unexpected dict payload from web_search")))
        logger.info("web_search_completed", result_count=len(results))
        return results
    except Exception as e:
        logger.exception("web_search_failed", error=str(e))
        raise


@tool("web_search")
async def web_search_tool(queries: list[str]) -> str:
    """Search the web for up to 3 queries executed concurrently in one go.

    Args:
        queries: A list of search query strings (at most 3 queries).

    Returns:
        Formatted string containing search results grouped for every query.
    """
    try:
        capped_queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()][:3]
        if not capped_queries:
            research_tool_calls_total.labels(tool="web_search", status="error").inc()
            return "No valid search queries provided."

        results = await execute_web_search(queries=capped_queries, max_results_per_query=5)
        research_tool_calls_total.labels(tool="web_search", status="success").inc()
        if not results:
            return "No search results found. Please retry once if this was a transient empty response."

        grouped: dict[str, list[dict[str, Any]]] = {q: [] for q in capped_queries}
        for item in results:
            q_key = str(item.get("query", ""))
            grouped.setdefault(q_key, []).append(item)

        sections: list[str] = []
        for q_text, items in grouped.items():
            header = f"### Query: {q_text}"
            if not items:
                sections.append(f"{header}\nNo search results found for this query.")
                continue
            item_lines = [
                f"[{idx}] Title: {r.get('title')}\nURL: {r.get('url')}\nSnippet: {r.get('snippet')}"
                for idx, r in enumerate(items, start=1)
            ]
            sections.append(header + "\n" + "\n\n".join(item_lines))

        return "\n\n".join(sections)
    except Exception as e:
        research_tool_calls_total.labels(tool="web_search", status="error").inc()
        return f"Error executing web search: {str(e)}"
