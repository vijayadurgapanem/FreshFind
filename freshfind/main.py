"""FastAPI HTTP server exposing /health, /find, /inspect, and /open."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__
from .extract import _authority_multiplier, _dedup_url_key, tokenize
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
from .service import FreshFindEngine, URLNotFoundError, _url_origin

AGENT_SEARCH_CONTRACT = "agent-search/1"
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_VALID_MODES = ("auto", "live", "corpus")
_SLICE_ID_RE = re.compile(r"^(p_[0-9a-f]+):(\d+):(\d+)$")
_DATE_YMD_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_FIND_MAX_BYTES = 65536
_INSPECT_MAX_BYTES = 65536
_OPEN_MAX_BYTES = 262144
_COMPAT_FIND_MAX_RESULTS = 10
_COMPAT_FIND_TOKEN_BUDGET = 2400
_COMPAT_FIND_MAX_PER_PAGE = 1
_COMPAT_INSPECT_MAX_OUTLINE = 200
_COMPAT_WHY_MAX_CHARS = 300
_COMPAT_WARNING_DETAIL_MAX_CHARS = 300
_COMPAT_SLICE_ID_MAX_CHARS = 200
_ALLOWED_WARNING_CODES = frozenset({"login_required", "not_found", "outdated", "injection", "partial", "other"})
_ALLOWED_ERROR_CODES = frozenset({"unsupported", "blocked", "not_found", "internal"})
_ALLOWED_ACCOUNT_KEYS = frozenset({"username", "password", "login_url", "cookie"})
_FRESHNESS_DISABLE_VALUES = frozenset(
    {"any", "all", "historical", "archive", "archived", "none", "off", "false", "ignore", "evergreen"}
)
_FRESHNESS_PREFER_VALUES = frozenset(
    {"latest", "recent", "fresh", "current", "new", "true", "on", "today", "week", "month", "year"}
)
_HISTORICAL_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_HISTORICAL_AS_OF_RE = re.compile(r"\bas\s+of\s+(?:19\d{2}|20\d{2})\b", re.IGNORECASE)
_CURRENT_INTENT_RE = re.compile(
    r"\b(?:latest|newest|current(?:ly)?|most\s+recent|today|now|this\s+year)\b",
    re.IGNORECASE,
)


def _is_historical_query(query: str | None, reference_date: str | None = None) -> bool:
    if not query or not query.strip():
        return False
    if _CURRENT_INTENT_RE.search(query):
        return False
    if _HISTORICAL_AS_OF_RE.search(query):
        return True
    ref_year = datetime.now(timezone.utc).year
    if reference_date:
        m_ref = re.match(r"^(\d{4})", reference_date.strip())
        if m_ref:
            ref_year = int(m_ref.group(1))
    years = [int(y) for y in _HISTORICAL_YEAR_RE.findall(query)]
    return any(1900 <= y <= ref_year - 1 for y in years)


def _format_date_ymd(raw: str | None) -> str | None:
    if not isinstance(raw, str):
        return None
    m = _DATE_YMD_RE.match(raw.strip())
    return m.group(1) if m else None


def _clip_chars(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip()


def _compat_slice_id(passage_id: str, char_start: int, char_end: int) -> str:
    raw = _make_slice_id(passage_id, char_start, char_end)
    if 1 <= len(raw) <= _COMPAT_SLICE_ID_MAX_CHARS:
        return raw
    digest = hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"p_{digest}:{char_start}:{char_end}"[:_COMPAT_SLICE_ID_MAX_CHARS]


def _classify_slice_kind(text: str) -> Literal["section", "table", "chart"]:
    if not text:
        return "section"
    if "[Chart/SVG]" in text or "[Canvas]" in text:
        return "chart"
    stripped = text.strip()
    if stripped.startswith("```"):
        return "section"
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if any(ln.startswith("Table: ") for ln in lines) and " | " in stripped:
        return "table"
    pipe_lines = sum(1 for ln in lines if " | " in ln and not ln.startswith("```"))
    if pipe_lines >= 2:
        return "table"
    return "section"


def _compute_trust(p: Any, query: str) -> float:
    base = 0.60 if getattr(p, "source_kind", "page") == "page" else 0.40
    auth_mult = _authority_multiplier(p.url, set(tokenize(query)))
    score = base + (auth_mult - 1.0) * 2.5
    freshness = getattr(p, "freshness", None)
    if freshness is not None:
        if freshness.is_likely_outdated:
            # Don't penalize authoritative historical records purely for age when the query targets a past year
            if freshness.deprecation_signals or not _is_historical_query(query):
                score -= 0.15
        elif freshness.date_source:
            score += (freshness.freshness_score - 0.5) * 0.16
    return round(max(0.0, min(1.0, score)), 3)


def _build_why(p: Any) -> str:
    text = re.sub(r"\s+", " ", getattr(p, "text", "") or "").strip()
    section = re.sub(r"\s+", " ", getattr(p, "section_path", "") or "").strip()
    prefix = "Search snippet fallback: " if getattr(p, "source_kind", "page") == "search_snippet" else ""
    if prefix:
        return _clip_chars(f"{prefix}{text}", _COMPAT_WHY_MAX_CHARS)
    if section and section != "Root" and len(section) < 120:
        combined = f"{section}: {text}" if text else section
        return _clip_chars(combined, _COMPAT_WHY_MAX_CHARS)
    return _clip_chars(text or getattr(p, "title", "") or getattr(p, "url", ""), _COMPAT_WHY_MAX_CHARS)


def _warning_obj(code: str, detail: str) -> dict[str, str]:
    safe_code = code if code in _ALLOWED_WARNING_CODES else "other"
    return {"code": safe_code, "detail": _clip_chars(detail, _COMPAT_WARNING_DETAIL_MAX_CHARS)}


def _classify_warning(message: str) -> dict[str, str]:
    low = (message or "").lower()
    if any(tok in low for tok in ("prompt-injection", "injection")):
        return _warning_obj("injection", message)
    if any(tok in low for tok in ("locked", "login", "paywall", "captcha", "http 401", "http 402", "http 403", "http 451")):
        return _warning_obj("login_required", message)
    if any(tok in low for tok in ("not found", "http 404")):
        return _warning_obj("not_found", message)
    if any(tok in low for tok in ("deprecation", "outdated", "stale", "eol")):
        return _warning_obj("outdated", message)
    if any(tok in low for tok in ("timed out", "cancelled", "snippet fallback", "partial", "truncated", "budget", "empty page", "http 202")):
        return _warning_obj("partial", message)
    return _warning_obj("other", message)


def _normalize_compat_warnings(
    raw_warnings: list[Any],
    freshness: FreshnessInfo | None = None,
    url: str = "",
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(obj: dict[str, str]) -> None:
        key = (obj["code"], obj["detail"])
        if obj["detail"] and key not in seen:
            seen.add(key)
            out.append(obj)

    for w in raw_warnings:
        if isinstance(w, dict) and isinstance(w.get("code"), str) and isinstance(w.get("detail"), str):
            _add(_warning_obj(w["code"], w["detail"]))
        elif isinstance(w, str) and w.strip():
            _add(_classify_warning(w))

    if freshness is not None:
        for msg in _freshness_warnings(freshness, url):
            _add(_warning_obj("outdated", msg))
    return out


def _json_response(content: dict[str, Any], *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        content=content,
        status_code=status_code,
        media_type="application/json; charset=utf-8",
    )


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    safe_code = code if code in _ALLOWED_ERROR_CODES else "internal"
    return _json_response(
        {"error": {"code": safe_code, "message": str(message)}},
        status_code=status_code,
    )


def _map_runtime_error(message: str) -> tuple[int, str]:
    low = (message or "").lower()
    if any(tok in low for tok in ("access locked", "http 401", "http 402", "http 403", "http 451", "blocked private", "blocked local", "http 202")):
        return 403, "blocked"
    if any(tok in low for tok in ("unsupported binary", "unsupported pdf", "unsupported url scheme", "unsupported")):
        return 415, "unsupported"
    if "not found" in low or "http 404" in low:
        return 404, "not_found"
    return 502, "internal"


def _parse_account(
    body: dict[str, Any],
) -> tuple[tuple[str | None, tuple[str, str, int | None] | None], JSONResponse | None]:
    raw = body.get("account")
    if raw is None:
        return (None, None), None
    if not isinstance(raw, dict):
        return (None, None), _error_response(400, "unsupported", "account must be an object or null")
    for key in _ALLOWED_ACCOUNT_KEYS:
        if key in raw and raw[key] is not None and not isinstance(raw[key], str):
            return (None, None), _error_response(400, "unsupported", f"account.{key} must be a string")
    extra_keys = set(raw.keys()) - _ALLOWED_ACCOUNT_KEYS
    if extra_keys:
        return (None, None), _error_response(400, "unsupported", "account contains unexpected fields")

    cookie = (raw.get("cookie") or "").strip() if isinstance(raw.get("cookie"), str) else ""
    login_url = (raw.get("login_url") or "").strip() if isinstance(raw.get("login_url"), str) else ""
    if cookie and login_url:
        origin = _url_origin(login_url)
        if origin is not None:
            return (cookie, origin), None
    return (None, None), None


def _compat_mode(body: dict[str, Any]) -> str:
    mode = body.get("mode")
    if isinstance(mode, str) and mode in _VALID_MODES:
        return mode
    source = body.get("source")
    if isinstance(source, str):
        s = source.strip().lower()
        if s == "corpus":
            return "corpus"
        if s in ("live", "web"):
            return "live"
        if s == "auto":
            return "auto"
    if os.environ.get("FRESHFIND_ALLOW_CORPUS_FALLBACK") == "1":
        return "auto"
    return "live"


def _compat_prefer_fresh(body: dict[str, Any], query: str | None = None) -> bool:
    raw = body.get("freshness")
    if raw is None:
        return not _is_historical_query(query, _compat_reference_date(body))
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
        or "source" in raw
        or "account" in raw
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
        why = str(results[0].get("why", ""))
        while why and _json_byte_len(out) > limit:
            why = why[: max(0, len(why) - 32)].strip()
            results[0] = {**results[0], "why": why}
    return out


def _compat_max_results(body: dict[str, Any]) -> int:
    raw = body.get("max_results")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return max(1, min(20, raw))
    return _COMPAT_FIND_MAX_RESULTS


async def _compat_find(engine: FreshFindEngine, body: dict[str, Any]) -> JSONResponse:
    _acct, acct_err = _parse_account(body)
    if acct_err is not None:
        return acct_err

    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return _error_response(400, "unsupported", "query must be a non-empty string")

    raw_role = body.get("role")
    role = raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else None
    max_results = _compat_max_results(body)

    try:
        resp = await engine.find(
            FindRequest(
                query=query.strip(),
                mode=_compat_mode(body),  # type: ignore[arg-type]
                max_results=max_results,
                token_budget=_COMPAT_FIND_TOKEN_BUDGET,
                max_passages_per_page=_COMPAT_FIND_MAX_PER_PAGE,
                prefer_fresh=_compat_prefer_fresh(body, query.strip()),
                role=role,
                reference_date=_compat_reference_date(body),
            )
        )
    except Exception as exc:  # noqa: BLE001
        return _error_response(500, "internal", f"Search failed: {type(exc).__name__}")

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
        raw_date = (p.freshness.modified_at or p.freshness.published_at) if p.freshness is not None else None
        item: dict[str, Any] = {
            "url": p.url,
            "title": p.title or p.url,
            "date": _format_date_ymd(raw_date),
            "trust": _compute_trust(p, resp.query),
            "why": _build_why(p),
            "snippet": p.text[:320].strip(),
            "section": p.section_path,
            "score": p.score,
            "source_kind": p.source_kind,
        }
        if p.freshness is not None:
            item["published_at"] = raw_date
            item["outdated"] = p.freshness.is_likely_outdated
        results.append(item)

    payload = _fit_find_response_bytes(
        {
            "contract": AGENT_SEARCH_CONTRACT,
            "query": resp.query,
            "results": results,
            "warnings": _normalize_compat_warnings(resp.warnings),
        }
    )
    return _json_response(payload)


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
    (cookie_header, allowed_origin), acct_err = _parse_account(body)
    if acct_err is not None:
        return acct_err

    url = body.get("url")
    if not isinstance(url, str) or not url.strip():
        return _error_response(400, "unsupported", "url must be a non-empty string")

    req_url = url.strip()
    raw_query = body.get("query")
    query = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else None
    raw_role = body.get("role")
    role = raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else None

    try:
        resp = await engine.open(
            OpenRequest(
                url=req_url,
                query=query,
                max_tokens=1500,
                check_drift=False,
                prefer_fresh=_compat_prefer_fresh(body, query),
                role=role,
                mode=_compat_mode(body),  # type: ignore[arg-type]
                reference_date=_compat_reference_date(body),
            ),
            cookie_header=cookie_header,
            allowed_cookie_origin=allowed_origin,
        )
    except URLNotFoundError as exc:
        return _error_response(404, "not_found", str(exc))
    except RuntimeError as exc:
        status, code = _map_runtime_error(str(exc))
        return _error_response(status, code, str(exc))
    except Exception as exc:  # noqa: BLE001
        return _error_response(500, "internal", f"Inspect failed: {type(exc).__name__}")

    def _outline_entry(p: Any) -> dict[str, Any]:
        return {
            "slice_id": _compat_slice_id(p.passage_id, p.char_start, p.char_end),
            "kind": _classify_slice_kind(p.text),
            "title": p.section_path or resp.title or resp.url,
            "tokens": max(0, int(p.token_estimate)),
            "heading": p.section_path,
            "section_path": p.section_path,
            "token_estimate": max(0, int(p.token_estimate)),
            "preview": p.text[:240].strip(),
            "score": p.score,
        }

    # Include top query-ranked passages first, then ensure every remaining document section is represented
    outline: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    covered_sections: set[str] = set()
    for p in resp.passages:
        if len(outline) >= _COMPAT_INSPECT_MAX_OUTLINE:
            break
        outline.append(_outline_entry(p))
        seen_ids.add(p.passage_id)
        covered_sections.add(p.section_path)

    cached = None if (cookie_header and allowed_origin == _url_origin(req_url)) else (
        engine.cache.get_page(req_url) or engine.cache.get_page(resp.url)
    )
    if cached is not None and len(outline) < _COMPAT_INSPECT_MAX_OUTLINE:
        full_doc = engine._doc_from_cached(cached)
        q_tok_set = set(tokenize(query)) if query else set()
        # Pass 1: every unrepresented section so long tables cannot starve later sections
        # Pass 2: distinct table continuation chunks sharing an already-covered section_path
        # Pass 3: remaining non-table passages in long sections so facts in passage #2..#N are discoverable
        unrep_sections: list[Any] = []
        remaining_tables: list[Any] = []
        remaining_passages: list[Any] = []
        for p in full_doc.passages:
            if p.passage_id in seen_ids:
                continue
            if query is None or p.section_path not in covered_sections:
                unrep_sections.append(p)
                covered_sections.add(p.section_path)
            elif _classify_slice_kind(p.text) == "table":
                remaining_tables.append(p)
            else:
                remaining_passages.append(p)

        # IDF-weighted relevance scoring across all cached passages (emphasizes rare tokens, numbers, years & phrases)
        if query and q_tok_set:
            doc_freq: dict[str, int] = {}
            tok_cache: dict[str, set[str]] = {}
            for p in full_doc.passages:
                ptoks = set(tokenize(f"{p.section_path} {p.text}"))
                tok_cache[p.passage_id] = ptoks
                for qt in q_tok_set:
                    if qt in ptoks:
                        doc_freq[qt] = doc_freq.get(qt, 0) + 1
            n_total = max(1, len(full_doc.passages))
            q_phrase = re.sub(r"\s+", " ", query.lower()).strip()

            def _idf_score(p: Any) -> float:
                ptoks = tok_cache.get(p.passage_id) or set(tokenize(f"{p.section_path} {p.text}"))
                score = 0.0
                for qt in q_tok_set & ptoks:
                    df = doc_freq.get(qt, 1)
                    idf = math.log((n_total - df + 0.5) / (df + 0.5) + 1.0)
                    # Boost distinguishing numbers, years, and version strings
                    weight = 1.6 if any(ch.isdigit() for ch in qt) else 1.0
                    score += idf * weight
                if len(q_phrase) >= 6 and q_phrase in (p.text or "").lower():
                    score += 3.0
                return score

            if len(full_doc.passages) > _COMPAT_INSPECT_MAX_OUTLINE:
                unrep_sections.sort(key=_idf_score, reverse=True)
                remaining_tables.sort(key=_idf_score, reverse=True)
            remaining_passages.sort(key=_idf_score, reverse=True)

        for bucket in (unrep_sections, remaining_tables, remaining_passages):
            for p in bucket:
                if len(outline) >= _COMPAT_INSPECT_MAX_OUTLINE:
                    break
                if p.passage_id in seen_ids:
                    continue
                outline.append(_outline_entry(p))
                seen_ids.add(p.passage_id)
            if len(outline) >= _COMPAT_INSPECT_MAX_OUTLINE:
                break

    warnings = _normalize_compat_warnings(resp.warnings, freshness=resp.freshness, url=resp.url)
    payload = _fit_inspect_response_bytes(
        {
            "contract": AGENT_SEARCH_CONTRACT,
            "url": resp.url,
            "title": resp.title,
            "outline": outline[:_COMPAT_INSPECT_MAX_OUTLINE],
            "related_links": [l.model_dump() for l in resp.related_links],
            "freshness": _freshness_metadata(resp.freshness),
            "warnings": warnings,
        }
    )
    return _json_response(payload)


async def _compat_open(engine: FreshFindEngine, body: dict[str, Any]) -> JSONResponse:
    (cookie_header, allowed_origin), acct_err = _parse_account(body)
    if acct_err is not None:
        return acct_err

    url = body.get("url")
    slice_id = body.get("slice_id")
    if not isinstance(url, str) or not url.strip():
        return _error_response(400, "unsupported", "url must be a non-empty string")
    if not isinstance(slice_id, str) or not slice_id.strip():
        return _error_response(400, "unsupported", "slice_id must be a non-empty string")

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
            ),
            cookie_header=cookie_header,
            allowed_cookie_origin=allowed_origin,
        )
    except URLNotFoundError as exc:
        return _error_response(404, "not_found", str(exc))
    except RuntimeError as exc:
        status, code = _map_runtime_error(str(exc))
        return _error_response(status, code, str(exc))
    except Exception as exc:  # noqa: BLE001
        return _error_response(500, "internal", f"Open failed: {type(exc).__name__}")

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
    if content is None and match is not None and not (cookie_header and allowed_origin == _url_origin(req_url)):
        start, end = int(match.group(2)), int(match.group(3))
        cached = engine.cache.get_page(req_url) or engine.cache.get_page(resp.url)
        if cached is not None and 0 <= start < end <= len(cached.clean_text):
            content = cached.clean_text[start:end]
            section_path = next(
                (sec for sec, txt in cached.sections.items() if content[:80] in txt),
                None,
            )

    if content is None:
        return _error_response(404, "not_found", f"Slice not found for {resp.url}: {req_slice_id}")

    raw_date = resp.freshness.modified_at or resp.freshness.published_at
    warnings = _normalize_compat_warnings(resp.warnings, freshness=resp.freshness, url=resp.url)
    payload = {
        "contract": AGENT_SEARCH_CONTRACT,
        "url": resp.url,
        "title": resp.title,
        "slice_id": req_slice_id,
        "kind": _classify_slice_kind(content),
        "section_path": section_path,
        "content": content,
        "date": _format_date_ymd(raw_date),
        "related_links": [l.model_dump() for l in resp.related_links],
        "freshness": _freshness_metadata(resp.freshness),
        "warnings": warnings,
    }
    if payload["related_links"] and _json_byte_len(payload) > _OPEN_MAX_BYTES:
        payload["related_links"] = []
    return _json_response(payload)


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

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            return FileResponse(_STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        info = app.state.engine.health_info()
        return HealthResponse(version=__version__, **info)

    @app.post("/find", response_model=FindResponse)
    async def find(request: Request) -> Any:
        try:
            raw = await _parse_json_body(request)
        except HTTPException as exc:
            return _error_response(exc.status_code, "unsupported", str(exc.detail))
        if _is_compat_find(raw):
            return await _compat_find(app.state.engine, raw)
        try:
            req = FindRequest.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=jsonable_encoder(exc.errors())) from exc
        return await app.state.engine.find(req)

    @app.post("/inspect", response_model=InspectResponse)
    async def inspect(request: Request) -> Any:
        try:
            raw = await _parse_json_body(request)
        except HTTPException as exc:
            return _error_response(exc.status_code, "unsupported", str(exc.detail))
        if _is_compat_inspect(raw):
            return await _compat_inspect(app.state.engine, raw)
        try:
            req = InspectRequest.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=jsonable_encoder(exc.errors())) from exc
        return await app.state.engine.inspect(req)

    @app.post("/open", response_model=OpenResponse)
    async def open_page(request: Request) -> Any:
        try:
            raw = await _parse_json_body(request)
        except HTTPException as exc:
            return _error_response(exc.status_code, "unsupported", str(exc.detail))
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
