"""FastAPI HTTP server exposing /health, /find, /inspect, and /open."""

from __future__ import annotations

import json
import os
import re
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import __version__
from .extract import _dedup_url_key
from .models import (
    FindRequest,
    FindResponse,
    FreshnessInfo,
    HealthResponse,
    InspectRequest,
    InspectResponse,
    OpenRequest,
    OpenResponse,
)
from .service import FreshFindEngine, URLNotFoundError

AGENT_SEARCH_CONTRACT = "agent-search/1"
_VALID_MODES = ("auto", "live", "corpus")
_SLICE_ID_RE = re.compile(r"^(p_[0-9a-f]+):(\d+):(\d+)$")
_FIND_MAX_BYTES = 65536
_INSPECT_MAX_BYTES = 65536
_OPEN_MAX_BYTES = 262144
_COMPAT_FIND_MAX_RESULTS = 10
_COMPAT_FIND_TOKEN_BUDGET = 2400
_COMPAT_FIND_MAX_PER_PAGE = 1
_FRESHNESS_DISABLE_VALUES = frozenset(
    {"any", "all", "historical", "archive", "archived", "none", "off", "false", "ignore", "evergreen"}
)
_FRESHNESS_PREFER_VALUES = frozenset(
    {"latest", "recent", "fresh", "current", "new", "true", "on", "today", "week", "month", "year"}
)


def _compat_mode(body: dict[str, Any]) -> str:
    mode = body.get("mode")
    if isinstance(mode, str) and mode in _VALID_MODES:
        return mode
    if os.environ.get("FRESHFIND_ALLOW_CORPUS_FALLBACK") == "1":
        return "auto"
    return "live"


def _compat_prefer_fresh(body: dict[str, Any]) -> bool:
    raw = body.get("freshness")
    if raw is None:
        return True
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in _FRESHNESS_DISABLE_VALUES:
            return False
        if val in _FRESHNESS_PREFER_VALUES:
            return True
        return True
    if isinstance(raw, dict):
        if isinstance(raw.get("prefer_fresh"), bool):
            return raw["prefer_fresh"]
        mode = raw.get("mode")
        if isinstance(mode, str):
            m = mode.strip().lower()
            if m in _FRESHNESS_DISABLE_VALUES:
                return False
            if m in _FRESHNESS_PREFER_VALUES:
                return True
    return True


def _compat_reference_date(body: dict[str, Any]) -> str | None:
    ref = body.get("reference_date")
    return ref.strip() if isinstance(ref, str) and ref.strip() else None


def _freshness_metadata(freshness: FreshnessInfo) -> dict[str, Any]:
    return {
        "freshness_score": freshness.freshness_score,
        "is_likely_outdated": freshness.is_likely_outdated,
        "published_at": freshness.published_at,
        "modified_at": freshness.modified_at,
        "primary_version": freshness.primary_version,
        "age_days": freshness.age_days,
        "deprecation_signals": list(freshness.deprecation_signals),
    }


def _freshness_warnings(freshness: FreshnessInfo, url: str) -> list[str]:
    out: list[str] = []
    if freshness.deprecation_signals:
        out.append(
            f"Deprecation notice on {url}: {', '.join(freshness.deprecation_signals)}."
        )
    elif freshness.is_likely_outdated:
        reasons = "; ".join(freshness.staleness_signals[:3]) or "content may be stale"
        out.append(f"Outdated page warning for {url}: {reasons}.")
    return out


def _merge_warnings(base: list[str], extra: list[str]) -> list[str]:
    merged = list(base)
    seen = set(base)
    for w in extra:
        if w not in seen:
            seen.add(w)
            merged.append(w)
    return merged


def _is_compat_find(raw: Any) -> bool:
    return isinstance(raw, dict) and (
        raw.get("contract") == AGENT_SEARCH_CONTRACT
        or "role" in raw
        or "freshness" in raw
    )


def _is_compat_inspect(raw: Any) -> bool:
    return isinstance(raw, dict) and (
        raw.get("contract") == AGENT_SEARCH_CONTRACT
        or ("url" in raw and not any(k in raw for k in ("claim", "urls", "passages")))
    )


def _is_compat_open(raw: Any) -> bool:
    return isinstance(raw, dict) and (
        raw.get("contract") == AGENT_SEARCH_CONTRACT
        or ("slice_id" in raw and "url" in raw)
    )


def _is_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _make_slice_id(passage_id: str, char_start: int, char_end: int) -> str:
    return f"{passage_id}:{char_start}:{char_end}"


async def _parse_json_body(request: Request) -> Any:
    try:
        return await request.json()
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc


def _json_byte_len(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def _fit_find_response_bytes(payload: dict[str, Any], limit: int = _FIND_MAX_BYTES) -> dict[str, Any]:
    """Ensure /find compatibility JSON stays strictly within the benchmark byte cap."""
    if _json_byte_len(payload) <= limit:
        return payload
    results = list(payload.get("results", []))
    warnings = list(payload.get("warnings", []))
    out = {**payload, "results": results, "warnings": warnings}
    while len(results) > 1 and _json_byte_len(out) > limit:
        results.pop()
    while warnings and _json_byte_len(out) > limit:
        warnings.pop()
    if results and _json_byte_len(out) > limit:
        snippet = str(results[0].get("snippet", ""))
        while snippet and _json_byte_len(out) > limit:
            snippet = snippet[: max(0, len(snippet) - 64)].strip()
            results[0] = {**results[0], "snippet": snippet}
    return out


def _compat_max_results(body: dict[str, Any]) -> int:
    raw = body.get("max_results")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return max(1, min(20, raw))
    return _COMPAT_FIND_MAX_RESULTS


async def _compat_find(engine: FreshFindEngine, body: dict[str, Any]) -> JSONResponse:
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return JSONResponse(status_code=400, content={"error": "invalid_request", "detail": "query must be a non-empty string"})

    raw_role = body.get("role")
    role = raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else None
    max_results = _compat_max_results(body)

    resp = await engine.find(
        FindRequest(
            query=query.strip(),
            mode=_compat_mode(body),  # type: ignore[arg-type]
            max_results=max_results,
            token_budget=_COMPAT_FIND_TOKEN_BUDGET,
            max_passages_per_page=_COMPAT_FIND_MAX_PER_PAGE,
            prefer_fresh=_compat_prefer_fresh(body),
            role=role,
            reference_date=_compat_reference_date(body),
        )
    )
    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for p in resp.passages:
        if len(results) >= max_results:
            break
        if not _is_http_url(p.url):
            continue
        url_key = _dedup_url_key(p.url)
        if url_key in seen_urls:
            continue
        seen_urls.add(url_key)
        item: dict[str, Any] = {
            "url": p.url,
            "title": p.title,
            "snippet": p.text[:320].strip(),
            "section": p.section_path,
            "score": p.score,
            "source_kind": p.source_kind,
        }
        if p.freshness is not None:
            item["published_at"] = p.freshness.modified_at or p.freshness.published_at
            item["outdated"] = p.freshness.is_likely_outdated
        results.append(item)

    payload = _fit_find_response_bytes(
        {
            "contract": AGENT_SEARCH_CONTRACT,
            "query": resp.query,
            "results": results,
            "warnings": resp.warnings,
        }
    )
    return JSONResponse(content=payload)


def _fit_inspect_response_bytes(payload: dict[str, Any], limit: int = _INSPECT_MAX_BYTES) -> dict[str, Any]:
    """Keep /inspect JSON within the 64 KB cap while preserving as many section slices as possible."""
    if _json_byte_len(payload) <= limit:
        return payload
    outline = [dict(item) for item in payload.get("outline", [])]
    warnings = list(payload.get("warnings", []))
    out = {**payload, "outline": outline, "warnings": warnings}

    # 1. Shrink preview lengths first so every section slice_id and section_path survives
    for preview_cap in (160, 100, 60, 32, 0):
        for item in outline:
            if "preview" in item:
                if preview_cap == 0:
                    item.pop("preview", None)
                elif len(str(item["preview"])) > preview_cap:
                    item["preview"] = str(item["preview"])[:preview_cap].strip()
        if _json_byte_len(out) <= limit:
            return out

    # 2. Drop redundant heading / optional score fields and related_links before ever dropping a section
    for item in outline:
        if item.get("heading") == item.get("section_path"):
            item.pop("heading", None)
        item.pop("score", None)
    if _json_byte_len(out) <= limit:
        return out

    if out.get("related_links"):
        out["related_links"] = []
        if _json_byte_len(out) <= limit:
            return out

    # 3. Trim long warnings only if outline alone is still oversized
    while warnings and _json_byte_len(out) > limit:
        warnings.pop()
    while len(outline) > 1 and _json_byte_len(out) > limit:
        outline.pop()
    return out


async def _compat_inspect(engine: FreshFindEngine, body: dict[str, Any]) -> JSONResponse:
    url = body.get("url")
    if not isinstance(url, str) or not url.strip():
        return JSONResponse(status_code=400, content={"error": "invalid_request", "detail": "url must be a non-empty string"})

    req_url = url.strip()
    raw_query = body.get("query")
    query = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else None

    try:
        resp = await engine.open(
            OpenRequest(
                url=req_url,
                query=query,
                max_tokens=1500,
                check_drift=False,
                mode=_compat_mode(body),  # type: ignore[arg-type]
                reference_date=_compat_reference_date(body),
            )
        )
    except URLNotFoundError as exc:
        return JSONResponse(status_code=404, content={"error": "not_found", "detail": str(exc)})
    except RuntimeError as exc:
        return JSONResponse(status_code=502, content={"error": "fetch_failed", "detail": str(exc)})

    def _outline_entry(p: Any) -> dict[str, Any]:
        return {
            "slice_id": _make_slice_id(p.passage_id, p.char_start, p.char_end),
            "heading": p.section_path,
            "section_path": p.section_path,
            "token_estimate": p.token_estimate,
            "preview": p.text[:240].strip(),
            "score": p.score,
        }

    # Include top query-ranked passages first, then ensure every remaining document section is represented
    outline: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    covered_sections: set[str] = set()
    for p in resp.passages:
        outline.append(_outline_entry(p))
        seen_ids.add(p.passage_id)
        covered_sections.add(p.section_path)

    cached = engine.cache.get_page(req_url) or engine.cache.get_page(resp.url)
    if cached is not None:
        full_doc = engine._doc_from_cached(cached)
        for p in full_doc.passages:
            if p.passage_id in seen_ids:
                continue
            if query is None or p.section_path not in covered_sections:
                outline.append(_outline_entry(p))
                seen_ids.add(p.passage_id)
                covered_sections.add(p.section_path)

    warnings = _merge_warnings(resp.warnings, _freshness_warnings(resp.freshness, resp.url))
    payload = _fit_inspect_response_bytes(
        {
            "contract": AGENT_SEARCH_CONTRACT,
            "url": resp.url,
            "title": resp.title,
            "outline": outline,
            "related_links": [l.model_dump() for l in resp.related_links],
            "freshness": _freshness_metadata(resp.freshness),
            "warnings": warnings,
        }
    )
    return JSONResponse(content=payload)


async def _compat_open(engine: FreshFindEngine, body: dict[str, Any]) -> JSONResponse:
    url = body.get("url")
    slice_id = body.get("slice_id")
    if not isinstance(url, str) or not url.strip():
        return JSONResponse(status_code=400, content={"error": "invalid_request", "detail": "url must be a non-empty string"})
    if not isinstance(slice_id, str) or not slice_id.strip():
        return JSONResponse(status_code=400, content={"error": "invalid_request", "detail": "slice_id must be a non-empty string"})

    req_url = url.strip()
    req_slice_id = slice_id.strip()
    try:
        resp = await engine.open(
            OpenRequest(
                url=req_url,
                query=None,
                max_tokens=8000,
                check_drift=False,
                mode=_compat_mode(body),  # type: ignore[arg-type]
                reference_date=_compat_reference_date(body),
            )
        )
    except URLNotFoundError as exc:
        return JSONResponse(status_code=404, content={"error": "not_found", "detail": str(exc)})
    except RuntimeError as exc:
        return JSONResponse(status_code=502, content={"error": "fetch_failed", "detail": str(exc)})

    content: str | None = None
    section_path: str | None = None

    # 1. Exact passage match (with or without char span suffix)
    match = _SLICE_ID_RE.match(req_slice_id)
    for p in resp.passages:
        if p.passage_id == req_slice_id or (
            match is not None
            and p.passage_id == match.group(1)
            and p.char_start == int(match.group(2))
            and p.char_end == int(match.group(3))
        ):
            content = p.text
            section_path = p.section_path
            break

    # 2. Fallback to exact char span in the cached clean_text (handles cache-hit plain-text re-chunking)
    if content is None and match is not None:
        start, end = int(match.group(2)), int(match.group(3))
        cached = engine.cache.get_page(req_url) or engine.cache.get_page(resp.url)
        if cached is not None and 0 <= start < end <= len(cached.clean_text):
            content = cached.clean_text[start:end]
            section_path = next(
                (sec for sec, txt in cached.sections.items() if content[:80] in txt),
                None,
            )

    if content is None:
        return JSONResponse(
            status_code=404,
            content={"error": "slice_not_found", "detail": f"Slice not found for {resp.url}: {req_slice_id}"},
        )

    warnings = _merge_warnings(resp.warnings, _freshness_warnings(resp.freshness, resp.url))
    payload = {
        "contract": AGENT_SEARCH_CONTRACT,
        "url": resp.url,
        "title": resp.title,
        "slice_id": req_slice_id,
        "section_path": section_path,
        "content": content,
        "related_links": [l.model_dump() for l in resp.related_links],
        "freshness": _freshness_metadata(resp.freshness),
        "warnings": warnings,
    }
    if payload["related_links"] and _json_byte_len(payload) > _OPEN_MAX_BYTES:
        payload["related_links"] = []
    return JSONResponse(content=payload)


def create_app(engine: FreshFindEngine | None = None) -> FastAPI:
    owns_engine = engine is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if owns_engine:
            db_path = os.environ.get("FRESHFIND_DB_PATH", "freshfind_cache.db")
            corpus_dir = os.environ.get("FRESHFIND_CORPUS_DIR") or None
            allow_private = os.environ.get("FRESHFIND_ALLOW_PRIVATE", "0") == "1"
            app.state.engine = FreshFindEngine(
                db_path=db_path,
                corpus_dir=corpus_dir,
                allow_private=allow_private,
            )
        else:
            app.state.engine = engine
        try:
            yield
        finally:
            if owns_engine and hasattr(app.state, "engine"):
                app.state.engine.close()

    app = FastAPI(
        title="FreshFind",
        version=__version__,
        description=(
            "Lightweight agent search engine solving whole-page dumps (/find, /open), "
            "unsupported claims (/inspect), and outdated/drifting pages (freshness & snapshot diffs)."
        ),
        lifespan=lifespan,
    )
    if not owns_engine:
        app.state.engine = engine

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        info = app.state.engine.health_info()
        return HealthResponse(version=__version__, **info)

    @app.post("/find", response_model=FindResponse)
    async def find(request: Request) -> Any:
        raw = await _parse_json_body(request)
        if _is_compat_find(raw):
            return await _compat_find(app.state.engine, raw)
        try:
            req = FindRequest.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=jsonable_encoder(exc.errors())) from exc
        return await app.state.engine.find(req)

    @app.post("/inspect", response_model=InspectResponse)
    async def inspect(request: Request) -> Any:
        raw = await _parse_json_body(request)
        if _is_compat_inspect(raw):
            return await _compat_inspect(app.state.engine, raw)
        try:
            req = InspectRequest.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=jsonable_encoder(exc.errors())) from exc
        return await app.state.engine.inspect(req)

    @app.post("/open", response_model=OpenResponse)
    async def open_page(request: Request) -> Any:
        raw = await _parse_json_body(request)
        if _is_compat_open(raw):
            return await _compat_open(app.state.engine, raw)
        try:
            req = OpenRequest.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=jsonable_encoder(exc.errors())) from exc
        try:
            return await app.state.engine.open(req)
        except URLNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
