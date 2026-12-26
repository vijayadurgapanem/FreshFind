"""Pluggable search providers: local offline corpus, DuckDuckGo HTML (free), and optional API adapters."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from .extract import tokenize
from .models import SearchCandidate

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent.parent / "bench" / "corpus"


def _domain_matches(url: str, patterns: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == p.lower() or host.endswith("." + p.lower()) for p in patterns)


def filter_domains(
    candidates: list[SearchCandidate],
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
) -> list[SearchCandidate]:
    out: list[SearchCandidate] = []
    for c in candidates:
        if include_domains and not _domain_matches(c.url, include_domains):
            continue
        if exclude_domains and _domain_matches(c.url, exclude_domains):
            continue
        out.append(c)
    return out


class LocalCorpus:
    """Offline HTML/Markdown corpus driven by manifest.json for deterministic benchmarks."""

    def __init__(self, corpus_dir: str | Path | None = None) -> None:
        self.corpus_dir = Path(corpus_dir) if corpus_dir else DEFAULT_CORPUS_DIR
        self.docs: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        manifest_path = self.corpus_dir / "manifest.json"
        if not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("documents", []):
            file_path = self.corpus_dir / entry["file"]
            if not file_path.exists():
                continue
            html = file_path.read_text(encoding="utf-8")
            self.docs[entry["url"]] = {
                "url": entry["url"],
                "title": entry.get("title", entry["url"]),
                "file": entry["file"],
                "headers": {k.lower(): v for k, v in entry.get("headers", {}).items()},
                "html": html,
                "published_at": entry.get("published_at"),
                "tags": entry.get("tags", []),
            }

    @property
    def available(self) -> bool:
        return bool(self.docs)

    def get(self, url: str) -> dict[str, Any] | None:
        return self.docs.get(url)

    def search(self, query: str, max_results: int = 8) -> list[SearchCandidate]:
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return []
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in self.docs.values():
            title_toks = set(tokenize(doc["title"]))
            tag_toks = set(tokenize(" ".join(doc.get("tags", []))))
            # Fast strip tags for snippet matching
            body_text = re.sub(r"<[^>]+>", " ", doc["html"])
            body_toks = set(tokenize(body_text))

            title_hits = len(q_tokens & title_toks)
            tag_hits = len(q_tokens & tag_toks)
            body_hits = len(q_tokens & body_toks)
            score = title_hits * 3.0 + tag_hits * 2.5 + body_hits * 1.0
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[SearchCandidate] = []
        for idx, (_, doc) in enumerate(scored[:max_results], start=1):
            results.append(
                SearchCandidate(
                    url=doc["url"],
                    title=doc["title"],
                    snippet="",
                    rank=idx,
                    provider="local_corpus",
                    published_at=doc.get("published_at"),
                    raw_html=doc["html"],
                    headers=doc.get("headers", {}),
                )
            )
        return results


def _unwrap_ddg_url(href: str) -> str:
    if "duckduckgo.com/l/?" in href:
        qs = parse_qs(urlparse(href).query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


async def search_duckduckgo_html(query: str, max_results: int = 8, timeout: float = 10.0) -> tuple[list[SearchCandidate], str | None]:
    """Free zero-key search via DuckDuckGo HTML endpoint."""
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.post(
                DDG_HTML_URL,
                data={"q": query, "b": ""},
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml",
                },
            )
            if resp.status_code != 200:
                return [], f"DuckDuckGo returned HTTP {resp.status_code}"
            html = resp.text
            if "anomaly-modal" in html or "challenge-form" in html:
                return [], "DuckDuckGo returned a bot/CAPTCHA challenge"
            soup = BeautifulSoup(html, "html.parser")
            results: list[SearchCandidate] = []
            for idx, node in enumerate(soup.select(".result"), start=1):
                link = node.select_one("a.result__a")
                if not link or not link.get("href"):
                    continue
                url = _unwrap_ddg_url(str(link["href"]))
                if not url.startswith(("http://", "https://")):
                    continue
                title = link.get_text(" ", strip=True)
                snip_el = node.select_one(".result__snippet")
                snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
                results.append(
                    SearchCandidate(
                        url=url,
                        title=title,
                        snippet=snippet,
                        rank=idx,
                        provider="duckduckgo_html",
                    )
                )
                if len(results) >= max_results:
                    break
            return results, None
    except Exception as exc:  # noqa: BLE001
        return [], f"DuckDuckGo search error: {type(exc).__name__}: {exc}"


async def search_tavily_api(query: str, max_results: int = 8, timeout: float = 12.0) -> tuple[list[SearchCandidate], str | None]:
    api_key = (os.environ.get("TAVILY_API_KEY") or "").strip()
    if not api_key:
        return [], "TAVILY_API_KEY not set"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "query": query,
                    "max_results": min(20, max(1, max_results)),
                    "search_depth": "basic",
                    "include_raw_content": False,
                },
            )
            if resp.status_code != 200:
                return [], f"Tavily API returned HTTP {resp.status_code}"
            data = resp.json()
            out = [
                SearchCandidate(
                    url=r["url"],
                    title=r.get("title", r["url"]),
                    snippet=r.get("content", ""),
                    rank=i,
                    provider="tavily_api",
                    published_at=r.get("published_date"),
                )
                for i, r in enumerate(data.get("results", []), start=1)
                if r.get("url")
            ]
            return out, None
    except Exception as exc:  # noqa: BLE001
        return [], f"Tavily API error: {type(exc).__name__}"


async def search_brave_api(query: str, max_results: int = 8, timeout: float = 12.0) -> tuple[list[SearchCandidate], str | None]:
    api_key = os.environ.get("BRAVE_API_KEY")
    if not api_key:
        return [], "BRAVE_API_KEY not set"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": min(20, max_results)},
                headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
            )
            if resp.status_code != 200:
                return [], f"Brave API returned HTTP {resp.status_code}"
            data = resp.json()
            out = [
                SearchCandidate(
                    url=r["url"],
                    title=r.get("title", r["url"]),
                    snippet=r.get("description", ""),
                    rank=i,
                    provider="brave_api",
                    published_at=r.get("age"),
                )
                for i, r in enumerate(data.get("web", {}).get("results", []), start=1)
                if r.get("url")
            ]
            return out, None
    except Exception as exc:  # noqa: BLE001
        return [], f"Brave API error: {type(exc).__name__}: {exc}"


def list_configured_providers(corpus: LocalCorpus) -> list[str]:
    providers = []
    if corpus.available:
        providers.append("local_corpus")
    providers.append("duckduckgo_html")
    if (os.environ.get("TAVILY_API_KEY") or "").strip():
        providers.append("tavily_api")
    if os.environ.get("BRAVE_API_KEY"):
        providers.append("brave_api")
    return providers


async def run_search(
    query: str,
    *,
    mode: str = "auto",
    max_results: int = 6,
    corpus: LocalCorpus | None = None,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
) -> tuple[str, list[SearchCandidate], list[str]]:
    """Run search across configured providers according to mode."""
    warnings: list[str] = []
    active_corpus = corpus or LocalCorpus()

    if mode == "corpus":
        results = active_corpus.search(query, max_results=max_results * 2)
        results = filter_domains(results, include_domains, exclude_domains)[:max_results]
        if not active_corpus.available:
            warnings.append("Local corpus is empty or manifest.json not found.")
        return "local_corpus", results, warnings

    # Live / Auto search: prefer keyed APIs if present, else free DuckDuckGo HTML
    if (os.environ.get("TAVILY_API_KEY") or "").strip():
        tavily_limit = max_results * 2 if (include_domains or exclude_domains) else max_results
        results, err = await search_tavily_api(query, max_results=min(20, max(1, tavily_limit)))
        if not err and results:
            return "tavily_api", filter_domains(results, include_domains, exclude_domains)[:max_results], warnings
        if err:
            warnings.append(err)

    if os.environ.get("BRAVE_API_KEY"):
        results, err = await search_brave_api(query, max_results=max_results * 2)
        if not err and results:
            return "brave_api", filter_domains(results, include_domains, exclude_domains)[:max_results], warnings
        if err:
            warnings.append(err)

    results, err = await search_duckduckgo_html(query, max_results=max_results * 2)
    if not err and results:
        return "duckduckgo_html", filter_domains(results, include_domains, exclude_domains)[:max_results], warnings
    if err:
        warnings.append(err)

    # Auto mode falls back to local corpus cleanly when live search is rate-limited/offline
    if mode == "auto" and active_corpus.available:
        corpus_results = active_corpus.search(query, max_results=max_results * 2)
        corpus_results = filter_domains(corpus_results, include_domains, exclude_domains)[:max_results]
        warnings.append("Falling back to local corpus because live search returned no results.")
        return "local_corpus", corpus_results, warnings

    return "none", [], warnings
