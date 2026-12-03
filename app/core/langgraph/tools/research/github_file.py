"""GitHub file fetcher tool for inspecting repository code and configs."""

import re
from typing import (
    Any,
    Optional,
)

import httpx
from langchain_core.tools import tool
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.core.langgraph.failure_injector import (
    FailureInjectionError,
    FailureInjector,
)
from app.core.logging import logger
from app.core.metrics import research_tool_calls_total
from app.schemas.research_state import FailureInjectionConfig


def _clean_repo_name(segment: str) -> str:
    """Strip query strings, fragments, and .git suffix from repo name."""
    cleaned = segment.split("?", 1)[0].split("#", 1)[0].strip()
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    return cleaned


def _parse_repo_and_path(input_str: str) -> tuple[str, str, Optional[str], str]:
    """Parse owner, repo, optional explicit branch, and file path from flexible inputs."""
    cleaned = input_str.strip()

    # Matches github.com/owner/repo/blob/branch/path/to/file (or /raw/)
    blob_match = re.search(r"github\.com/([^/]+)/([^/]+)/(?:blob|raw)/([^/]+)/(.+)", cleaned)
    if blob_match:
        owner = blob_match.group(1)
        repo = _clean_repo_name(blob_match.group(2))
        branch = blob_match.group(3)
        file_path = blob_match.group(4).split("?", 1)[0].split("#", 1)[0].lstrip("/")
        return owner, repo, branch, file_path

    # Matches raw.githubusercontent.com/owner/repo/branch/path/to/file
    raw_match = re.search(r"raw\.githubusercontent\.com/([^/]+)/([^/]+)/([^/]+)/(.+)", cleaned)
    if raw_match:
        owner = raw_match.group(1)
        repo = _clean_repo_name(raw_match.group(2))
        branch = raw_match.group(3)
        file_path = raw_match.group(4).split("?", 1)[0].split("#", 1)[0].lstrip("/")
        return owner, repo, branch, file_path

    # Matches github.com/owner/repo:path/to/file (full URL + :file_path)
    url_colon_match = re.search(r"github\.com/([^/]+)/([^/:]+):(.+)", cleaned)
    if url_colon_match:
        owner = url_colon_match.group(1)
        repo = _clean_repo_name(url_colon_match.group(2))
        file_path = url_colon_match.group(3).strip().lstrip("/")
        return owner, repo, None, file_path

    # Matches owner/repo:path/to/file (only when not an http(s):// URL)
    if ":" in cleaned and not cleaned.startswith(("http://", "https://")):
        repo_part, file_path = cleaned.split(":", 1)
        owner, repo = repo_part.strip().split("/", 1)
        return owner.strip(), _clean_repo_name(repo), None, file_path.strip().lstrip("/")

    parts = [p for p in cleaned.split("/") if p]
    if len(parts) >= 3:
        owner = parts[0]
        repo = _clean_repo_name(parts[1])
        file_path = "/".join(parts[2:]).lstrip("/")
        return owner, repo, None, file_path

    raise ValueError(
        f"Could not parse repo and file path from: {input_str}. Expected 'owner/repo:path/to/file' or GitHub URL"
    )


def _combine_repo_and_file_path(repo: str, file_path: str) -> str:
    """Safely normalize repo (URL or owner/repo) with an optional separate file_path."""
    repo_clean = repo.strip().rstrip("/")
    file_clean = file_path.strip().lstrip("/")
    if not file_clean:
        return repo_clean

    # If repo is a full GitHub URL (not already a /blob/ URL), extract owner/repo cleanly
    url_match = re.search(r"github\.com/([^/]+)/([^/?#]+)$", repo_clean)
    if url_match:
        owner = url_match.group(1)
        repo_name = _clean_repo_name(url_match.group(2))
        return f"{owner}/{repo_name}:{file_clean}"

    # If repo already has owner/repo:something and file_path is also passed, prefer file_path
    if ":" in repo_clean and not repo_clean.startswith(("http://", "https://")):
        repo_base = repo_clean.split(":", 1)[0].strip()
        return f"{repo_base}:{file_clean}"

    return f"{repo_clean}:{file_clean}"


def _should_retry_github_file_error(exc: BaseException) -> bool:
    """Skip retries for injected failures, bad inputs, and non-retryable HTTP client errors."""
    if isinstance(exc, (FailureInjectionError, ValueError, FileNotFoundError)):
        return False
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code in (400, 401, 403, 404, 410, 422):
            return False
    return True


async def _lookup_default_branch(client: httpx.AsyncClient, owner: str, repo: str, headers: dict[str, str]) -> Optional[str]:
    """Query GitHub API for repository default branch when main/master both 404."""
    api_headers = {**headers, "Accept": "application/vnd.github.v3+json"}
    res = await client.get(f"https://api.github.com/repos/{owner}/{repo}", headers=api_headers)
    if res.status_code == 200:
        data = res.json()
        branch = data.get("default_branch")
        if isinstance(branch, str) and branch:
            return branch
    return None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=6),
    retry=retry_if_exception(_should_retry_github_file_error),
    reraise=True,
)
async def _fetch_file_content(
    owner: str,
    repo: str,
    branch: Optional[str],
    file_path: str,
    max_chars: int,
) -> dict[str, Any]:
    """Fetch raw file content from GitHub raw content URL."""
    headers = {"User-Agent": "Research-Agent-Evaluation-Harness"}
    if settings.GITHUB_TOKEN:
        headers["Authorization"] = f"token {settings.GITHUB_TOKEN}"

    branches = [branch] if branch else ["main", "master"]
    content: Optional[str] = None
    resolved_branch = branch or "main"
    last_404_response: Optional[httpx.Response] = None

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        for b in branches:
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{b}/{file_path}"
            res = await client.get(raw_url, headers=headers)
            if res.status_code == 200:
                content = res.text
                resolved_branch = b
                break
            if res.status_code == 404:
                last_404_response = res
                continue
            res.raise_for_status()

        # If main & master both 404 and no explicit branch was given, try repo's default_branch
        if content is None and branch is None:
            default_branch = await _lookup_default_branch(client, owner, repo, headers)
            if default_branch and default_branch not in branches:
                raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{default_branch}/{file_path}"
                res = await client.get(raw_url, headers=headers)
                if res.status_code == 200:
                    content = res.text
                    resolved_branch = default_branch
                elif res.status_code == 404:
                    last_404_response = res
                else:
                    res.raise_for_status()

    if content is None:
        if last_404_response is not None:
            last_404_response.raise_for_status()
        raise FileNotFoundError(f"File '{file_path}' not found in {owner}/{repo} (tried branches: {branches})")

    if len(content) > max_chars:
        content = content[:max_chars] + f"\n... [Truncated {len(content) - max_chars} characters]"

    return {
        "repo": f"{owner}/{repo}",
        "branch": resolved_branch,
        "file_path": file_path,
        "content": content,
        "length_chars": len(content),
    }


async def fetch_github_file(
    repo_file_identifier: str,
    max_chars: int = 12000,
    failure_config: Optional[FailureInjectionConfig] = None,
) -> dict[str, Any]:
    """Fetch raw content of a specific code or config file from a GitHub repository.

    Args:
        repo_file_identifier: Identifier format 'owner/repo:path/to/file' or GitHub blob URL.
        max_chars: Maximum characters to read.
        failure_config: Optional failure injection configuration.

    Returns:
        Dictionary containing repo, branch, file_path, content.
    """
    owner, repo, branch, file_path = _parse_repo_and_path(repo_file_identifier)
    logger.info("github_file_fetch_started", owner=owner, repo=repo, file_path=file_path)

    async def _run() -> dict[str, Any]:
        return await _fetch_file_content(owner, repo, branch, file_path, max_chars)

    try:
        result = await FailureInjector.maybe_intercept_tool("github_file", failure_config, _run)
        logger.info("github_file_fetch_completed", owner=owner, repo=repo, file_path=file_path)
        return result
    except Exception as e:
        logger.exception("github_file_fetch_failed", owner=owner, repo=repo, file_path=file_path, error=str(e))
        raise


@tool("github_file")
async def github_file_tool(repo: str, file_path: str = "") -> str:
    """Read a specific source code, configuration, or documentation file from a GitHub repository.

    Args:
        repo: Repository identifier (e.g. 'owner/repo' or 'owner/repo:path/to/file').
        file_path: Relative path to the file within the repository (e.g. 'README.md', 'pyproject.toml').

    Returns:
        Content of the requested file.
    """
    try:
        combined = _combine_repo_and_file_path(repo, file_path)
        data = await fetch_github_file(repo_file_identifier=combined, max_chars=8000)
        if not isinstance(data, dict) or not data:
            research_tool_calls_total.labels(tool="github_file", status="error").inc()
            return f"Empty response fetching GitHub file {repo}/{file_path}. Please retry once if transient."
        if "error" in data:
            research_tool_calls_total.labels(tool="github_file", status="error").inc()
            return f"Error fetching GitHub file {repo}/{file_path}: {data['error']}"

        research_tool_calls_total.labels(tool="github_file", status="success").inc()
        return (
            f"File: {data.get('file_path')} (Repo: {data.get('repo')} on branch {data.get('branch')})\n\n"
            f"{data.get('content')}"
        )
    except httpx.HTTPStatusError as e:
        research_tool_calls_total.labels(tool="github_file", status="error").inc()
        status_code = e.response.status_code
        reason = e.response.reason_phrase or "Error"
        return f"Error fetching GitHub file {repo}/{file_path} (HTTP {status_code} {reason}): {e}"
    except Exception as e:
        research_tool_calls_total.labels(tool="github_file", status="error").inc()
        return f"Error fetching GitHub file {repo}/{file_path}: {str(e)}"


