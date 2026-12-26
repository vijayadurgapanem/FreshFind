"""Multi-signal freshness, deprecation, version extraction, and snapshot drift detection."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from .cache import CachedPage, hash_content
from .extract import SENTENCE_SPLIT_RE, tokenize
from .models import DriftBreakingChange, DriftReport, DriftValueChange, FreshnessInfo

ISO_DATE_RE = re.compile(
    r"\b(20\d{2}|19\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?:[T ]([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?)?\b"
)
LONG_DATE_RE = re.compile(
    r"\b(?:(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2}),?\s+(20\d{2}|19\d{2})|(\d{1,2})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(20\d{2}|19\d{2}))\b",
    re.IGNORECASE,
)
LABELED_DATE_RE = re.compile(
    r"(?:last\s+updated|updated(?:\s+on)?|modified(?:\s+on)?|published(?:\s+on)?|revised(?:\s+on)?|effective(?:\s+date)?|as\s+of)[:\s]+([^\n|.;]{4,40})",
    re.IGNORECASE,
)
URL_VERSION_RE = re.compile(r"(?:^|/)(v\d+(?:\.\d+){0,2}|\d+\.\d+(?:\.\d+)?)(?:/|$)", re.IGNORECASE)
URL_MAJOR_DOC_VERSION_RE = re.compile(r"/(?:docs?|documentation|en|manual|releases?)/(\d{1,2})(?:/|$)", re.IGNORECASE)
SEMVER_RE = re.compile(
    r"(?:\b(?:version|release|ver\.?|v)\s*)?(\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9.]+)?)\b",
    re.IGNORECASE,
)
EXPLICIT_V_RE = re.compile(r"\bv(\d+(?:\.\d+){1,2})\b", re.IGNORECASE)

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_SELF_SUBJECT = r"this (?:page|guide|doc(?:umentation)?|api|version|release|sdk|library|package|module|project|product|service|tool|app|repo(?:sitory)?|spec(?:ification)?)"

# Explicit page-level notices safe to match in title, banners, or body text.
PAGE_LEVEL_DEPRECATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "deprecated page",
        re.compile(
            rf"\b(?:{_SELF_SUBJECT}\s+(?:is|has been)\s+(?:now\s+)?(?:deprecated|discontinued|retired)"
            r"|deprecated\s+(?:legacy\s+)?(?:doc(?:umentation)?|guide|api|version|release|product|project))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "end-of-life",
        re.compile(
            rf"\b{_SELF_SUBJECT}\s+(?:is|has reached|has hit)\s+(?:its\s+)?(?:end[\s-]of[\s-]life|\beol\b)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no longer maintained",
        re.compile(
            rf"\b{_SELF_SUBJECT}\s+is\s+(?:no longer|not)\s+(?:maintained|supported|updated|active)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "archived",
        re.compile(
            r"\b(?:this (?:repo(?:sitory)?|page|doc(?:umentation)?|api|project|product) is archived|archived documentation|\[archived\])\b",
            re.IGNORECASE,
        ),
    ),
    (
        "legacy documentation",
        re.compile(r"\b(?:legacy|outdated|obsolete)\s+(?:doc(?:umentation)?|guide|api|version|reference)\b", re.IGNORECASE),
    ),
    (
        "older version notice",
        re.compile(r"\b(?:reading|viewing|looking at)\s+(?:an?\s+)?(?:old(?:er)?|outdated|previous)\s+version\b", re.IGNORECASE),
    ),
]

# Contextual phrases that frequently appear incidentally in release tables or historical prose.
# Only treated as page-level deprecation when present in title or dedicated banner/alert elements.
CONTEXTUAL_DEPRECATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("end-of-life", re.compile(r"\b(?:end[\s-]of[\s-]life|\beol\b)\b", re.IGNORECASE)),
    ("no longer maintained", re.compile(r"\bno longer (?:maintained|supported|updated|active)\b", re.IGNORECASE)),
    ("superseded", re.compile(r"\b(?:superseded by|replaced by|migrated to)\b", re.IGNORECASE)),
    ("do not use", re.compile(r"\bdo not use (?:this|in production|static api keys)\b", re.IGNORECASE)),
]

# Retained for backward compatibility with callers inspecting the combined pattern list.
DEPRECATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = (
    PAGE_LEVEL_DEPRECATION_PATTERNS + CONTEXTUAL_DEPRECATION_PATTERNS
)

TITLE_DEPRECATION_RE = re.compile(r"\b(?:deprecated|legacy|archived|obsolete|outdated|eol|discontinued)\b", re.IGNORECASE)


def parse_date_string(raw: str | None) -> datetime | None:
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None

    # ISO-8601 attempt
    try:
        iso_candidate = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    # RFC 2822 (HTTP Last-Modified)
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError):
        pass

    # Embedded ISO date
    m = ISO_DATE_RE.search(s)
    if m:
        try:
            year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
            hour = int(m.group(4)) if m.group(4) else 0
            minute = int(m.group(5)) if m.group(5) else 0
            second = int(m.group(6)) if m.group(6) else 0
            return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
        except ValueError:
            pass

    # Long English date
    m2 = LONG_DATE_RE.search(s)
    if m2:
        try:
            if m2.group(1):
                month = MONTH_MAP[m2.group(1).lower()]
                day = int(m2.group(2))
                year = int(m2.group(3))
            else:
                day = int(m2.group(4))
                month = MONTH_MAP[m2.group(5).lower()]
                year = int(m2.group(6))
            return datetime(year, month, day, tzinfo=timezone.utc)
        except (ValueError, KeyError):
            pass

    return None


def _fmt_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_jsonld_dates(soup: BeautifulSoup) -> tuple[datetime | None, datetime | None]:
    pub: datetime | None = None
    mod: datetime | None = None

    def walk_obj(obj: Any) -> None:
        nonlocal pub, mod
        if isinstance(obj, list):
            for item in obj:
                walk_obj(item)
        elif isinstance(obj, dict):
            if not mod and isinstance(obj.get("dateModified"), str):
                mod = parse_date_string(obj["dateModified"])
            if not pub and isinstance(obj.get("datePublished"), str):
                pub = parse_date_string(obj["datePublished"])
            if "@graph" in obj:
                walk_obj(obj["@graph"])

    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.IGNORECASE)}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
            walk_obj(data)
        except (json.JSONDecodeError, TypeError):
            continue
    return pub, mod


def _parse_version_tuple(v: str | None) -> tuple[int, ...] | None:
    if not v:
        return None
    cleaned = v.strip().lower().lstrip("v")
    cleaned = cleaned.split("-", 1)[0]
    parts = cleaned.split(".")
    if not all(p.isdigit() for p in parts):
        return None
    nums = [int(p) for p in parts]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


def _normalize_version(v: str) -> str:
    return v.strip().lower().lstrip("v")


def _extract_versions(
    url: str,
    title: str,
    soup: BeautifulSoup | None,
    clean_text: str,
    *,
    meta_versions: list[str] | None = None,
) -> list[str]:
    scores: Counter[str] = Counter()

    # URL path signal (dominant signal for versioned docs like /3.13/, /v2/, /docs/17/)
    parsed_path = urlparse(url).path
    url_matched = False
    for m in URL_VERSION_RE.finditer(parsed_path):
        ver = _normalize_version(m.group(1))
        scores[ver] += 12
        url_matched = True
    if not url_matched:
        for m in URL_MAJOR_DOC_VERSION_RE.finditer(parsed_path):
            major = int(m.group(1))
            if 1 <= major <= 50:
                scores[str(major)] += 12

    # Meta tag signal
    if meta_versions is not None:
        for ver in meta_versions:
            scores[ver] += 10
    elif soup is not None:
        for name in ("version", "doc-version", "docs:version", "software-version", "api-version"):
            tag = soup.find("meta", attrs={"name": re.compile(f"^{re.escape(name)}$", re.IGNORECASE)})
            if tag and tag.get("content"):
                m = SEMVER_RE.search(str(tag["content"]))
                if m:
                    scores[_normalize_version(m.group(1))] += 10

    # Title signal
    for m in EXPLICIT_V_RE.finditer(title):
        scores[_normalize_version(m.group(1))] += 7
    for m in re.finditer(r"\b(?:version|release|v|python|django|postgresql|flask|pydantic)\s*(\d+(?:\.\d+){0,2})\b", title, re.IGNORECASE):
        scores[_normalize_version(m.group(1))] += 7
    for m in re.finditer(r"\bdocumentation:\s*(\d{1,2})\s*:", title, re.IGNORECASE):
        scores[m.group(1)] += 7

    # Body explicit vX.Y(.Z) signals (capped weight so historical "Changed in version X.Y" notes don't override URL/title)
    body_counts: Counter[str] = Counter()
    for m in EXPLICIT_V_RE.finditer(clean_text[:6000]):
        body_counts[_normalize_version(m.group(1))] += 1
    for m in re.finditer(r"\b(?:version|release)\s+(\d+\.\d+(?:\.\d+)?)\b", clean_text[:6000], re.IGNORECASE):
        body_counts[_normalize_version(m.group(1))] += 1
    for ver, cnt in body_counts.items():
        scores[ver] += min(6, cnt * 2)

    # Filter out unlikely dates/IPs (e.g. 2024.01) unless they appeared in URL/meta
    filtered = [
        (ver, sc)
        for ver, sc in scores.items()
        if not (ver.startswith(("19", "20")) and len(ver.split(".")[0]) == 4 and sc < 5)
    ]
    # Merge prefix scores so a more specific version (e.g. 1.2.0) inherits weight from shorter (1.2)
    merged: dict[str, int] = {v: s for v, s in filtered}
    for v1, s1 in filtered:
        for v2, _ in filtered:
            if v1 != v2 and v2.startswith(v1 + "."):
                merged[v2] = merged.get(v2, 0) + s1
    ranked = sorted(
        merged.items(),
        key=lambda kv: (kv[1], len(kv[0].split(".")), _parse_version_tuple(kv[0]) or (0, 0, 0)),
        reverse=True,
    )
    return [v for v, _ in ranked[:6]]


def extract_html_signals(soup: BeautifulSoup) -> dict[str, Any]:
    """Extract read-only freshness metadata from a parsed BeautifulSoup tree before DOM mutation."""
    pub_dt: datetime | None = None
    mod_dt: datetime | None = None
    date_source: str | None = None

    ld_pub, ld_mod = _extract_jsonld_dates(soup)
    if ld_mod:
        mod_dt = ld_mod
        date_source = "json-ld:dateModified"
    if ld_pub:
        pub_dt = ld_pub
        if not date_source:
            date_source = "json-ld:datePublished"

    mod_meta_keys = (
        ("property", "article:modified_time"),
        ("property", "og:updated_time"),
        ("name", "last-modified"),
        ("name", "modified"),
        ("name", "dcterms.modified"),
        ("itemprop", "dateModified"),
    )
    pub_meta_keys = (
        ("property", "article:published_time"),
        ("name", "pubdate"),
        ("name", "publish-date"),
        ("name", "date"),
        ("name", "dc.date"),
        ("name", "dcterms.created"),
        ("itemprop", "datePublished"),
    )
    if not mod_dt:
        for attr, val in mod_meta_keys:
            tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(val)}$", re.IGNORECASE)})
            if tag and tag.get("content"):
                parsed = parse_date_string(str(tag["content"]))
                if parsed:
                    mod_dt = parsed
                    date_source = f"meta:{val}"
                    break
    if not pub_dt:
        for attr, val in pub_meta_keys:
            tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(val)}$", re.IGNORECASE)})
            if tag and tag.get("content"):
                parsed = parse_date_string(str(tag["content"]))
                if parsed:
                    pub_dt = parsed
                    if not date_source:
                        date_source = f"meta:{val}"
                    break

    if not mod_dt:
        for t in soup.find_all("time"):
            dt_attr = t.get("datetime") or t.get_text(" ", strip=True)
            parsed = parse_date_string(str(dt_attr))
            if parsed:
                if not pub_dt:
                    pub_dt = parsed
                    if not date_source:
                        date_source = "html:time"
                elif parsed > pub_dt:
                    mod_dt = parsed
                    date_source = "html:time"

    meta_versions: list[str] = []
    for name in ("version", "doc-version", "docs:version", "software-version", "api-version"):
        tag = soup.find("meta", attrs={"name": re.compile(f"^{re.escape(name)}$", re.IGNORECASE)})
        if tag and tag.get("content"):
            m = SEMVER_RE.search(str(tag["content"]))
            if m:
                meta_versions.append(_normalize_version(m.group(1)))

    banner_parts: list[str] = []
    for el in soup.find_all(["aside", "header"]):
        banner_parts.append(el.get_text(" ", strip=True))
    for el in soup.find_all(attrs={"role": re.compile(r"^(?:alert|banner|note|status)$", re.IGNORECASE)}):
        banner_parts.append(el.get_text(" ", strip=True))
    for el in soup.find_all(class_=re.compile(r"\b(?:banner|alert|warning|deprecated|outdated|notice|eol)\b", re.IGNORECASE)):
        banner_parts.append(el.get_text(" ", strip=True))
    banner_text = " ".join(p for p in banner_parts if p)[:4000]

    return {
        "pub_dt": pub_dt,
        "mod_dt": mod_dt,
        "date_source": date_source,
        "meta_versions": meta_versions,
        "banner_text": banner_text,
    }


def analyze_freshness(
    *,
    url: str,
    title: str,
    html: str | None,
    clean_text: str,
    headers: dict[str, str] | None = None,
    reference_date: str | None = None,
    html_signals: dict[str, Any] | None = None,
) -> FreshnessInfo:
    """Compute freshness signals, version detection, deprecation flags, and staleness score."""
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    now_dt = parse_date_string(reference_date) or datetime.now(timezone.utc)

    signals = html_signals
    if signals is None and html and "<" in html:
        signals = extract_html_signals(BeautifulSoup(html, "html.parser"))

    pub_dt: datetime | None = signals["pub_dt"] if signals else None
    mod_dt: datetime | None = signals["mod_dt"] if signals else None
    date_source: str | None = signals["date_source"] if signals else None
    meta_versions: list[str] | None = signals["meta_versions"] if signals else None
    banner_text: str = signals["banner_text"] if signals else ""

    # Visible body date labels
    if not mod_dt or not pub_dt:
        for m in LABELED_DATE_RE.finditer(clean_text[:5000]):
            label = m.group(0).lower()
            parsed = parse_date_string(m.group(1))
            if not parsed:
                continue
            if any(k in label for k in ("updated", "modified", "revised", "as of")):
                if not mod_dt or parsed > mod_dt:
                    mod_dt = parsed
                    date_source = "body:updated"
            elif not pub_dt:
                pub_dt = parsed
                if not date_source:
                    date_source = "body:published"

    # HTTP Last-Modified header
    lm_header = hdrs.get("last-modified")
    lm_dt = parse_date_string(lm_header)
    if not mod_dt and lm_dt:
        mod_dt = lm_dt
        date_source = "http:last-modified"

    # Effective timestamp for age
    effective_dt = mod_dt or pub_dt
    age_days: int | None = None
    if effective_dt is not None:
        age_days = max(0, (now_dt - effective_dt).days)

    # Versions
    versions = _extract_versions(url, title, None, clean_text, meta_versions=meta_versions)
    primary_version = versions[0] if versions else None

    # Deprecation & staleness signals:
    # - Check explicit page-level notices across title, banners, and leading body text.
    # - Check contextual phrases (EOL, superseded, no longer maintained, etc.) ONLY in title/banner elements
    #   so current release histories and encyclopedia articles discussing older versions are not penalized.
    deprecation_signals: list[str] = []
    if TITLE_DEPRECATION_RE.search(title):
        deprecation_signals.append("deprecated")
    header_banner_text = f"{title}\n{banner_text}"
    full_scan_text = f"{header_banner_text}\n{clean_text[:8000]}"
    for label, pattern in PAGE_LEVEL_DEPRECATION_PATTERNS:
        if pattern.search(full_scan_text) and label not in deprecation_signals:
            deprecation_signals.append(label)
    for label, pattern in CONTEXTUAL_DEPRECATION_PATTERNS:
        if pattern.search(header_banner_text) and label not in deprecation_signals:
            deprecation_signals.append(label)

    staleness_signals: list[str] = list(deprecation_signals)

    # Recency scoring curve
    if age_days is None:
        score = 0.55
        staleness_signals.append("no publication or modified date found")
    elif age_days <= 30:
        score = 0.98
    elif age_days <= 90:
        score = 0.90
    elif age_days <= 180:
        score = 0.78
    elif age_days <= 365:
        score = 0.62
    elif age_days <= 730:
        score = 0.40
        staleness_signals.append(f"content is {age_days} days old (>1 year)")
    elif age_days <= 1095:
        score = 0.25
        staleness_signals.append(f"content is {age_days} days old (>2 years)")
    else:
        score = 0.14
        staleness_signals.append(f"content is {age_days} days old (>3 years)")

    # Explicit deprecation penalty
    if deprecation_signals:
        score = min(score, 0.25) - min(0.15, 0.05 * (len(deprecation_signals) - 1))
        score = max(0.05, score)

    # Legacy URL path hint
    path_lower = urlparse(url).path.lower()
    if any(seg in path_lower for seg in ("/legacy/", "/archive/", "/archived/", "/deprecated/", "/old/")):
        staleness_signals.append("legacy/archive URL path")
        score = max(0.05, min(score, 0.22))

    # Flag likely outdated
    is_likely_outdated = bool(
        deprecation_signals
        or (age_days is not None and age_days > 540)
        or any(seg in path_lower for seg in ("/legacy/", "/archive/", "/archived/", "/deprecated/", "/old/"))
        or score < 0.35
    )

    return FreshnessInfo(
        published_at=_fmt_iso(pub_dt),
        modified_at=_fmt_iso(mod_dt),
        last_modified_header=lm_header,
        etag=hdrs.get("etag"),
        detected_versions=versions,
        primary_version=primary_version,
        deprecation_signals=deprecation_signals,
        staleness_signals=staleness_signals,
        freshness_score=round(score, 3),
        age_days=age_days,
        is_likely_outdated=is_likely_outdated,
        date_source=date_source,
        reference_date=_fmt_iso(now_dt),
    )


_PERMALINK_SUFFIX_RE = re.compile(r"\s*[¶#§🔗]+\s*$")
_SECTION_NUM_PREFIX_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+")


def _clean_heading_segment(seg: str) -> str:
    s = _PERMALINK_SUFFIX_RE.sub("", seg.strip())
    s = _SECTION_NUM_PREFIX_RE.sub("", s)
    return s.strip()


def _normalize_sections(sections: dict[str, str]) -> dict[str, str]:
    """Normalize section paths (strip h1 prefix, permalink glyphs, section numbers) while preserving clean labels."""
    merged_text: dict[str, str] = {}
    display_label: dict[str, str] = {}
    for k, v in sections.items():
        if " > " in k:
            sub = k.split(" > ", 1)[1]
            parts = [_clean_heading_segment(p) for p in sub.split(" > ")]
            parts = [p for p in parts if p]
            if not parts:
                canonical = "__root__"
                label = "__root__"
            else:
                label = " > ".join(parts)
                canonical = label.lower()
        else:
            canonical = "__root__"
            label = "__root__"
        display_label.setdefault(canonical, label)
        merged_text[canonical] = f"{merged_text[canonical]}\n\n{v}" if canonical in merged_text else v
    return {display_label[c]: text for c, text in merged_text.items()}


def _diff_sections(prev_sections: dict[str, str], cur_sections: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """Diff normalized sections case-insensitively while returning clean display labels."""
    prev_norm = _normalize_sections(prev_sections)
    cur_norm = _normalize_sections(cur_sections)
    prev_by_key = {k.lower(): (k, v) for k, v in prev_norm.items()}
    cur_by_key = {k.lower(): (k, v) for k, v in cur_norm.items()}
    prev_keys = set(prev_by_key.keys())
    cur_keys = set(cur_by_key.keys())
    added = sorted(cur_by_key[k][0] for k in (cur_keys - prev_keys))
    removed = sorted(prev_by_key[k][0] for k in (prev_keys - cur_keys))
    modified = sorted(
        cur_by_key[k][0]
        for k in (prev_keys & cur_keys)
        if hash_content(prev_by_key[k][1]) != hash_content(cur_by_key[k][1])
    )
    return added, removed, modified


_TIME_TO_SECONDS = {
    "ms": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "day": 86400.0,
    "days": 86400.0,
}
_MEM_TO_MB = {"kb": 1.0 / 1024.0, "mb": 1.0, "gb": 1024.0, "tb": 1024.0 * 1024.0}

_DURATION_RE = re.compile(
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(ms|seconds?|sec|minutes?|min|hours?|days?|s)\b",
    re.IGNORECASE,
)
_MEMORY_RE = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(kb|mb|gb|tb)\b", re.IGNORECASE)
_RATE_RE = re.compile(
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(requests?\s+per\s+(?:minute|second|hour)|req/(?:min|s|sec|hr)|qps)\b",
    re.IGNORECASE,
)
_BURST_RATE_RE = re.compile(
    r"burst(?:\s+\w+){0,3}\s+(\d+(?:,\d{3})*(?:\.\d+)?)\s*(requests?\s+per\s+(?:minute|second|hour)|req/(?:min|s|sec|hr)|qps)\b",
    re.IGNORECASE,
)
_RETRY_RE = re.compile(
    r"retr(?:y|ies)(?:\s+up\s+to)?\s+(\d+)\s*(times?|attempts?)\b",
    re.IGNORECASE,
)
_RUNTIME_RE = re.compile(
    r"\b(python|node(?:\.js)?|golang|go|java|ruby|rust|php)\s+v?(\d+\.\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_METHOD_ENDPOINT_RE = re.compile(
    r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(/[a-zA-Z0-9._:/{}-]{2,64})\b"
)
_PATH_ENDPOINT_RE = re.compile(
    r"(?<![a-zA-Z0-9:/._-])(/(?:oauth|api|metrics|healthz|readyz|livez|graphql|webhooks?|v\d+(?:\.\d+)?(?:/[a-zA-Z0-9._:{}-]+)+)(?:/[a-zA-Z0-9._:{}-]+)*)\b"
)
_REMOVAL_CTX_RE = re.compile(
    r"\b(?:removed|deprecated|discontinued|http\s*410|410\s*gone|no longer supported|end[\s-]of[\s-]life)\b",
    re.IGNORECASE,
)


def _iter_section_sentences(sections: dict[str, str]) -> list[tuple[str, str]]:
    """Split normalized sections into (section_name, verbatim_sentence) pairs."""
    norm = _normalize_sections(sections)
    out: list[tuple[str, str]] = []
    for sec, body in norm.items():
        for line in body.splitlines():
            s = line.strip()
            if not s:
                continue
            for part in SENTENCE_SPLIT_RE.split(s):
                p = part.strip()
                if p:
                    out.append((sec, p))
    return out


def _trim_excerpt(text: str, max_len: int = 240) -> str:
    t = text.strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 3].rsplit(" ", 1)[0] + "..."


def _fmt_num(num_str: str) -> str:
    cleaned = num_str.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned


def _norm_time_display(num_str: str, unit_raw: str) -> tuple[str, float]:
    n = float(_fmt_num(num_str))
    u = unit_raw.lower()
    sec = n * _TIME_TO_SECONDS.get(u, 1.0)
    if u in ("s", "sec", "second", "seconds"):
        return f"{_fmt_num(num_str)}s", sec
    if u == "ms":
        return f"{_fmt_num(num_str)} ms", sec
    if u in ("min", "minute", "minutes"):
        return f"{_fmt_num(num_str)} min", sec
    if u in ("hour", "hours"):
        label = "hour" if n == 1 else "hours"
        return f"{_fmt_num(num_str)} {label}", sec
    if u in ("day", "days"):
        label = "day" if n == 1 else "days"
        return f"{_fmt_num(num_str)} {label}", sec
    return f"{_fmt_num(num_str)} {u}", sec


def _norm_rate_display(num_str: str, unit_raw: str) -> tuple[str, float]:
    n = float(_fmt_num(num_str))
    u = unit_raw.lower()
    if "minute" in u or "/min" in u:
        return f"{_fmt_num(num_str)} req/min", n
    if "hour" in u or "/hr" in u:
        return f"{_fmt_num(num_str)} req/hr", n * (1.0 / 60.0)
    return f"{_fmt_num(num_str)} req/s", n * 60.0


def _norm_mem_display(num_str: str, unit_raw: str) -> tuple[str, float]:
    n = float(_fmt_num(num_str))
    u = unit_raw.upper()
    return f"{_fmt_num(num_str)} {u}", n * _MEM_TO_MB.get(u.lower(), 1.0)


def _extract_doc_facts(
    sections: dict[str, str],
) -> tuple[
    dict[str, tuple[str, str, float | str, str, str]],
    dict[str, tuple[bool, str, str]],
    dict[str, tuple[str, str, str]],
    list[tuple[str, str]],
]:
    """Extract context-anchored technical facts from a document's sections.

    Returns:
      - metrics: {topic_key: (kind, display_value, canonical_val, section, excerpt)}
      - endpoints: {normalized_endpoint: (is_removed_notice, section, excerpt)}
      - states: {feature_key: (state, section, excerpt)}
      - deprecations: [(section, excerpt)]
    """
    metrics: dict[str, tuple[str, str, float | str, str, str]] = {}
    endpoints: dict[str, tuple[bool, str, str]] = {}
    states: dict[str, tuple[str, str, str]] = {}
    deprecations: list[tuple[str, str]] = []
    seen_dep: set[str] = set()

    for sec, sent in _iter_section_sentences(sections):
        low = sent.lower()
        ex = _trim_excerpt(sent)

        # 1. Deprecation / removal notices
        if _REMOVAL_CTX_RE.search(low) and len(sent) >= 20:
            if ex not in seen_dep:
                seen_dep.add(ex)
                deprecations.append((sec, ex))

        # 2. Runtime versions (Python 3.9, Node 20, etc.)
        for m in _RUNTIME_RE.finditer(sent):
            rt = m.group(1).lower().replace("node.js", "node").replace("golang", "go")
            ver = m.group(2)
            key = f"runtime:{rt}"
            if key not in metrics:
                metrics[key] = ("runtime_version", f"{rt.title()} {ver}", ver, sec, ex)

        # 3. Timeouts (distinct from shutdown drain / keep-alive / health probe!)
        if "timeout" in low:
            dm = _DURATION_RE.search(sent)
            if dm:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                if "http" in low:
                    topic = "http_timeout"
                elif "connect" in low:
                    topic = "connect_timeout"
                elif "read" in low:
                    topic = "read_timeout"
                elif "idle" in low:
                    topic = "idle_timeout"
                elif "request" in low:
                    topic = "request_timeout"
                else:
                    topic = "timeout"
                key = f"timeout:{topic}"
                if key not in metrics:
                    metrics[key] = ("timeout", disp, sec_val, sec, ex)

        # 4. Context-scoped durations (never lumped together merely for sharing 's')
        if "shutdown" in low or "drain" in low:
            dm = _DURATION_RE.search(sent)
            if dm and "duration:shutdown_drain" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:shutdown_drain"] = ("config_default", disp, sec_val, sec, ex)
        if "audit" in low and ("retain" in low or "retention" in low):
            dm = _DURATION_RE.search(sent)
            if dm and "duration:audit_log_retention" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:audit_log_retention"] = ("config_default", disp, sec_val, sec, ex)
        if "token cache" in low:
            dm = _DURATION_RE.search(sent)
            if dm and "duration:token_cache_ttl" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:token_cache_ttl"] = ("config_default", disp, sec_val, sec, ex)
        if "access token" in low and "expir" in low:
            dm = _DURATION_RE.search(sent)
            if dm and "duration:access_token_expiry" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:access_token_expiry"] = ("config_default", disp, sec_val, sec, ex)
        if ("jwt" in low or "assertion" in low) and "expir" in low:
            dm = _DURATION_RE.search(sent)
            if dm and "duration:jwt_assertion_expiry" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:jwt_assertion_expiry"] = ("config_default", disp, sec_val, sec, ex)
        if "webhook" in low and "retr" in low:
            dm = _DURATION_RE.search(sent)
            if dm and "duration:webhook_retry_interval" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:webhook_retry_interval"] = ("config_default", disp, sec_val, sec, ex)
        if "default ttl" in low:
            dm = _DURATION_RE.search(sent)
            if dm and "duration:default_ttl" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:default_ttl"] = ("config_default", disp, sec_val, sec, ex)
        if "keep-alive" in low or "keepalive" in low:
            dm = _DURATION_RE.search(sent)
            if dm and "duration:keep_alive" not in metrics:
                disp, sec_val = _norm_time_display(dm.group(1), dm.group(2))
                metrics["duration:keep_alive"] = ("config_default", disp, sec_val, sec, ex)

        # 5. Rate limits (separate base rate limit from burst limit)
        if "rate limit" in low or "requests per " in low or "req/min" in low or "req/s" in low or "qps" in low:
            burst_match = _BURST_RATE_RE.search(sent)
            burst_span = burst_match.span() if burst_match else None
            for rm in _RATE_RE.finditer(sent):
                if burst_span and rm.start() >= burst_span[0] and rm.end() <= burst_span[1]:
                    disp, rval = _norm_rate_display(rm.group(1), rm.group(2))
                    if "rate:burst_rate_limit" not in metrics:
                        metrics["rate:burst_rate_limit"] = ("numeric", disp, rval, sec, ex)
                    continue
                disp, rval = _norm_rate_display(rm.group(1), rm.group(2))
                if "rate:rate_limit" not in metrics:
                    metrics["rate:rate_limit"] = ("numeric", disp, rval, sec, ex)

        # 6. Memory limit
        if "memory" in low and ("limit" in low or "worker" in low):
            mm = _MEMORY_RE.search(sent)
            if mm and "config:worker_memory_limit" not in metrics:
                disp, mb_val = _norm_mem_display(mm.group(1), mm.group(2))
                metrics["config:worker_memory_limit"] = ("config_default", disp, mb_val, sec, ex)

        # 7. Retry count
        rtm = _RETRY_RE.search(sent)
        if rtm and "config:retry_count" not in metrics:
            cnt = _fmt_num(rtm.group(1))
            metrics["config:retry_count"] = ("config_default", f"{cnt} times", float(cnt), sec, ex)

        # 8. Endpoints (method + path, or standalone API path)
        is_rem = bool(re.search(r"\b(?:removed|deprecated|http\s*410|410\s*gone)\b", low))
        found_spans: list[tuple[int, int]] = []
        for em in _METHOD_ENDPOINT_RE.finditer(sent):
            ep = f"{em.group(1).upper()} {em.group(2).rstrip('.,;:)')}"
            found_spans.append(em.span())
            prev = endpoints.get(ep)
            if prev is None or (is_rem and not prev[0]):
                endpoints[ep] = (is_rem, sec, ex)
        for pm in _PATH_ENDPOINT_RE.finditer(sent):
            if any(pm.start() >= s and pm.end() <= e for s, e in found_spans):
                continue
            path = pm.group(1).rstrip(".,;:)")
            # Skip bare doc-version references like /v3.2/auth when part of a doc link only
            if re.fullmatch(r"/v\d+\.\d+/(?:auth|config|docs?|install|quickstart|api|limits|webhooks|sdks)", path, re.IGNORECASE):
                continue
            prev = endpoints.get(path)
            if prev is None or (is_rem and not prev[0]):
                endpoints[path] = (is_rem, sec, ex)

        # 9. Auth mechanisms & security requirements
        def _classify_auth_state(txt: str) -> str | None:
            if re.search(r"\b(?:removed|rejected|http\s*401|401|discontinued)\b", txt):
                return "removed/rejected"
            if re.search(r"\bnot supported|unsupported|disabled\b", txt):
                return "not supported"
            if re.search(r"\brequires?|must use|mandatory\b", txt):
                return "required"
            if re.search(r"\bdeprecated|do not use\b", txt):
                return "deprecated"
            if re.search(r"\benabled by default\b", txt):
                return "enabled by default"
            if re.search(r"\b(?:used|supports?|authenticate by sending|relied on)\b", txt):
                return "supported/used"
            return None

        if "pkce" in low:
            if re.search(r"\bwithout\b[^.]{0,60}\bpkce\b", low):
                st = "not supported"
            else:
                st = _classify_auth_state(low)
            if st and (
                "auth:oauth2_pkce" not in states
                or (states["auth:oauth2_pkce"][0] == "not supported" and "not supported" in low)
            ):
                if "auth:oauth2_pkce" not in states or "not supported" in low:
                    states["auth:oauth2_pkce"] = (st, sec, ex)
        if "static" in low and "api key" in low:
            st = _classify_auth_state(low)
            if st and "auth:static_api_keys" not in states:
                states["auth:static_api_keys"] = (st, sec, ex)
        if "hmac-sha256" in low:
            if "auth:webhook_signing" not in states:
                states["auth:webhook_signing"] = ("HMAC-SHA256", sec, ex)
        elif "sha-1 hmac" in low or "hmac-sha1" in low:
            if "auth:webhook_signing" not in states:
                states["auth:webhook_signing"] = ("HMAC-SHA1", sec, ex)
        if "passkey" in low or "webauthn" in low:
            st = _classify_auth_state(low) or "supported/added"
            if "auth:passkey_federation" not in states:
                states["auth:passkey_federation"] = (st, sec, ex)
        if "dpop" in low:
            st = _classify_auth_state(low) or "required/added"
            if "auth:dpop" not in states:
                states["auth:dpop"] = (st, sec, ex)

        # 10. Config defaults / feature support
        if "async streaming" in low:
            if "not supported" in low or "unsupported" in low:
                st = "not supported"
            elif "disabled by default" in low:
                st = "disabled by default"
            elif "enabled by default" in low:
                st = "enabled by default"
            else:
                st = None
            if st and "config:async_streaming" not in states:
                states["config:async_streaming"] = (st, sec, ex)
        if "structured json logging" in low:
            if "external formatter plugin" in low:
                states.setdefault("config:logging_format", ("plain text (JSON via plugin)", sec, ex))
            elif "built in" in low or "built-in" in low:
                states.setdefault("config:logging_format", ("structured JSON (built-in)", sec, ex))
        elif "plain text lines" in low:
            states.setdefault("config:logging_format", ("plain text", sec, ex))

    return metrics, endpoints, states, deprecations


_TOPIC_LABELS = {
    "runtime:python": "Python runtime requirement",
    "runtime:node": "Node.js runtime requirement",
    "runtime:go": "Go runtime requirement",
    "runtime:java": "Java runtime requirement",
    "runtime:ruby": "Ruby runtime requirement",
    "runtime:rust": "Rust runtime requirement",
    "runtime:php": "PHP runtime requirement",
    "timeout:http_timeout": "Default HTTP timeout",
    "timeout:connect_timeout": "Connect timeout",
    "timeout:read_timeout": "Read timeout",
    "timeout:idle_timeout": "Idle timeout",
    "timeout:request_timeout": "Request timeout",
    "timeout:timeout": "Timeout",
    "rate:rate_limit": "Rate limit",
    "rate:burst_rate_limit": "Burst rate limit",
    "config:worker_memory_limit": "Default worker memory limit",
    "config:retry_count": "Retry attempts",
    "duration:shutdown_drain": "Graceful shutdown drain time",
    "duration:audit_log_retention": "Audit log retention",
    "duration:token_cache_ttl": "Token cache TTL",
    "duration:access_token_expiry": "Access token expiry",
    "duration:jwt_assertion_expiry": "JWT assertion expiry",
    "duration:webhook_retry_interval": "Webhook retry interval",
    "duration:default_ttl": "Default TTL",
    "duration:keep_alive": "Keep-alive duration",
    "auth:oauth2_pkce": "OAuth2 PKCE authentication",
    "auth:static_api_keys": "Static API keys",
    "auth:webhook_signing": "Webhook signature algorithm",
    "auth:passkey_federation": "Passkey federation",
    "auth:dpop": "DPoP sender-constrained tokens",
    "config:async_streaming": "Async streaming default",
    "config:logging_format": "Default logging format",
}


def _extract_value_changes(
    *,
    older_sections: dict[str, str],
    newer_sections: dict[str, str],
    older_url: str | None,
    newer_url: str | None,
    older_freshness: FreshnessInfo | None = None,
    newer_freshness: FreshnessInfo | None = None,
) -> tuple[list[DriftValueChange], list[DriftBreakingChange], list[str]]:
    """Detect structured, context-anchored value/endpoint/auth/deprecation drift."""
    old_m, old_ep, old_st, old_dep = _extract_doc_facts(older_sections)
    new_m, new_ep, new_st, new_dep = _extract_doc_facts(newer_sections)

    value_changes: list[DriftValueChange] = []
    breaking_changes: list[DriftBreakingChange] = []
    deprecations: list[str] = []

    # 1. Matched metric changes (same canonical topic only!)
    for key in sorted(set(old_m.keys()) & set(new_m.keys())):
        kind, o_disp, o_val, o_sec, o_ex = old_m[key]
        _, n_disp, n_val, n_sec, n_ex = new_m[key]
        if isinstance(o_val, float) and isinstance(n_val, float):
            if abs(o_val - n_val) < 1e-9:
                continue
        elif str(o_val) == str(n_val):
            continue

        label = _TOPIC_LABELS.get(key, key.split(":", 1)[-1].replace("_", " "))
        is_breaking = kind == "runtime_version" or key in (
            "config:worker_memory_limit",
            "duration:token_cache_ttl",
        )
        conf = 0.9 if kind in ("runtime_version", "timeout") else 0.82
        value_changes.append(
            DriftValueChange(
                kind=kind,  # type: ignore[arg-type]
                topic=key.split(":", 1)[-1],
                section_old=o_sec,
                section_new=n_sec,
                old_value=o_disp,
                new_value=n_disp,
                breaking=is_breaking,
                excerpt_old=o_ex,
                excerpt_new=n_ex,
                confidence=conf,
                detail=f"{label}: {o_disp} -> {n_disp}",
            )
        )
        if is_breaking:
            b_kind = "runtime_bump" if kind == "runtime_version" else "config_default"
            breaking_changes.append(
                DriftBreakingChange(
                    kind=b_kind,  # type: ignore[arg-type]
                    severity="high" if kind == "runtime_version" else "medium",
                    detail=f"{label} changed from {o_disp} to {n_disp}",
                    source_url=newer_url,
                    excerpt=n_ex,
                )
            )

    # 2. Auth & config state changes
    for key in sorted(set(old_st.keys()) | set(new_st.keys())):
        if key in old_st and key in new_st:
            o_state, o_sec, o_ex = old_st[key]
            n_state, n_sec, n_ex = new_st[key]
            if o_state == n_state:
                continue
        elif key in new_st and key.startswith("auth:"):
            o_state, o_sec, o_ex = "not mentioned", None, ""
            n_state, n_sec, n_ex = new_st[key]
        else:
            continue

        kind = "auth" if key.startswith("auth:") else "config_default"
        label = _TOPIC_LABELS.get(key, key.split(":", 1)[-1].replace("_", " "))
        is_breaking = kind == "auth" and (
            "removed" in n_state
            or "rejected" in n_state
            or "required" in n_state
            or o_state == "HMAC-SHA1"
        )
        if kind == "config_default" and o_state == "not supported" and "enabled" in n_state:
            is_breaking = False
        elif kind == "config_default" and "disabled" in n_state:
            is_breaking = True

        value_changes.append(
            DriftValueChange(
                kind=kind,  # type: ignore[arg-type]
                topic=key.split(":", 1)[-1],
                section_old=o_sec,
                section_new=n_sec,
                old_value=o_state,
                new_value=n_state,
                breaking=is_breaking,
                excerpt_old=o_ex,
                excerpt_new=n_ex,
                confidence=0.86 if (o_ex and n_ex) else 0.72,
                detail=f"{label}: {o_state} -> {n_state}",
            )
        )
        if is_breaking:
            breaking_changes.append(
                DriftBreakingChange(
                    kind="auth_change" if kind == "auth" else "config_default",
                    severity="high" if kind == "auth" else "medium",
                    detail=f"{label} changed: {o_state} -> {n_state}",
                    source_url=newer_url,
                    excerpt=n_ex or o_ex,
                )
            )

    # 3. API endpoint additions / removals
    all_eps = sorted(set(old_ep.keys()) | set(new_ep.keys()))
    for ep in all_eps:
        in_old = ep in old_ep
        in_new = ep in new_ep
        if in_new and new_ep[ep][0]:
            # Explicitly marked removed/deprecated in newer doc
            _, n_sec, n_ex = new_ep[ep]
            o_sec, o_ex = (old_ep[ep][1], old_ep[ep][2]) if in_old else (None, "")
            value_changes.append(
                DriftValueChange(
                    kind="endpoint",
                    topic="api_endpoint",
                    section_old=o_sec,
                    section_new=n_sec,
                    old_value="active" if in_old else "previously documented",
                    new_value="removed/deprecated",
                    breaking=True,
                    excerpt_old=o_ex,
                    excerpt_new=n_ex,
                    confidence=0.9,
                    detail=f"Endpoint removed/deprecated: {ep}",
                )
            )
            breaking_changes.append(
                DriftBreakingChange(
                    kind="removed_endpoint",
                    severity="high",
                    detail=f"Endpoint removed/deprecated: {ep}",
                    source_url=newer_url,
                    excerpt=n_ex,
                )
            )
        elif in_old and not in_new:
            _, o_sec, o_ex = old_ep[ep]
            value_changes.append(
                DriftValueChange(
                    kind="endpoint",
                    topic="api_endpoint",
                    section_old=o_sec,
                    section_new=None,
                    old_value="present",
                    new_value="absent",
                    breaking=True,
                    excerpt_old=o_ex,
                    excerpt_new="",
                    confidence=0.72,
                    detail=f"Endpoint absent in newer version: {ep}",
                )
            )
            breaking_changes.append(
                DriftBreakingChange(
                    kind="removed_endpoint",
                    severity="high",
                    detail=f"Endpoint absent in newer version: {ep}",
                    source_url=older_url,
                    excerpt=o_ex,
                )
            )
        elif in_new and not in_old:
            _, n_sec, n_ex = new_ep[ep]
            value_changes.append(
                DriftValueChange(
                    kind="endpoint",
                    topic="api_endpoint",
                    section_old=None,
                    section_new=n_sec,
                    old_value="absent",
                    new_value="added",
                    breaking=False,
                    excerpt_old="",
                    excerpt_new=n_ex,
                    confidence=0.82,
                    detail=f"Endpoint added: {ep}",
                )
            )

    # 4. Deprecations summary
    if older_freshness and older_freshness.deprecation_signals:
        deprecations.append(
            f"Older doc flagged: {', '.join(older_freshness.deprecation_signals)}"
        )
    if newer_freshness and newer_freshness.deprecation_signals:
        deprecations.append(
            f"Newer doc flagged: {', '.join(newer_freshness.deprecation_signals)}"
        )
    old_dep_texts = {t for _, t in old_dep}
    for _, ex in new_dep:
        if ex not in old_dep_texts:
            deprecations.append(f"Newer doc notice: {ex}")
            if any(k in ex.lower() for k in ("removed", "410", "deprecated", "no longer supported")):
                breaking_changes.append(
                    DriftBreakingChange(
                        kind="deprecation",
                        severity="high" if "removed" in ex.lower() or "410" in ex.lower() else "medium",
                        detail="Deprecation/removal notice in newer doc",
                        source_url=newer_url,
                        excerpt=ex,
                    )
                )

    # Deduplicate breaking changes by detail
    dedup_bc: list[DriftBreakingChange] = []
    seen_bc: set[str] = set()
    for bc in breaking_changes:
        key = f"{bc.kind}:{bc.excerpt[:80]}"
        if key not in seen_bc:
            seen_bc.add(key)
            dedup_bc.append(bc)

    return value_changes, dedup_bc, deprecations[:10]


def compare_documents(
    *,
    url_a: str,
    title_a: str,
    clean_text_a: str,
    sections_a: dict[str, str],
    freshness_a: FreshnessInfo,
    url_b: str,
    title_b: str,
    clean_text_b: str,
    sections_b: dict[str, str],
    freshness_b: FreshnessInfo,
) -> DriftReport:
    """Compare two different documentation URLs/versions and extract structured drift."""
    va = _parse_version_tuple(freshness_a.primary_version)
    vb = _parse_version_tuple(freshness_b.primary_version)
    da = parse_date_string(freshness_a.modified_at or freshness_a.published_at)
    db = parse_date_string(freshness_b.modified_at or freshness_b.published_at)

    # Order older -> newer automatically
    swapped = False
    ordering_basis = "request order"
    if va and vb and va != vb:
        if va > vb:
            swapped = True
        ordering_basis = "semver"
    elif da and db and da != db:
        if da > db:
            swapped = True
        ordering_basis = "timestamp"

    if swapped:
        old_url, old_text, old_secs, old_fr = url_b, clean_text_b, sections_b, freshness_b
        new_url, new_text, new_secs, new_fr = url_a, clean_text_a, sections_a, freshness_a
    else:
        old_url, old_text, old_secs, old_fr = url_a, clean_text_a, sections_a, freshness_a
        new_url, new_text, new_secs, new_fr = url_b, clean_text_b, sections_b, freshness_b

    old_hash = hash_content(old_text)
    new_hash = hash_content(new_text)
    old_ver = old_fr.primary_version
    new_ver = new_fr.primary_version
    ver_changed = (old_ver or "") != (new_ver or "")

    version_direction = "same"
    if ver_changed:
        ot = _parse_version_tuple(old_ver)
        nt = _parse_version_tuple(new_ver)
        if ot and nt:
            version_direction = "upgrade" if nt > ot else ("downgrade" if nt < ot else "same")
        else:
            version_direction = "changed"

    added, removed, modified = _diff_sections(old_secs, new_secs)

    prev_toks = set(tokenize(old_text))
    cur_toks = set(tokenize(new_text))
    similarity = 1.0 if (not prev_toks and not cur_toks) else len(prev_toks & cur_toks) / max(1, len(prev_toks | cur_toks))

    value_changes, breaking_changes, deprecations = _extract_value_changes(
        older_sections=old_secs,
        newer_sections=new_secs,
        older_url=old_url,
        newer_url=new_url,
        older_freshness=old_fr,
        newer_freshness=new_fr,
    )

    # Confidence calculation grounded in available signals
    conf = 0.50
    if ordering_basis == "semver":
        conf += 0.22
    elif ordering_basis == "timestamp":
        conf += 0.14
    if old_fr.modified_at or old_fr.published_at:
        conf += 0.06
    if new_fr.modified_at or new_fr.published_at:
        conf += 0.06
    if value_changes:
        conf += 0.06
    conf = round(min(0.92, conf), 2)

    limitations = [
        "Value-level changes use deterministic topic-scoped regex/lexical heuristics rather than semantic/NLI or OpenAPI schema diffing.",
        f"Older vs newer ordering inferred via {ordering_basis}.",
        "Unmatched free-form prose changes appear in section diffs and token similarity rather than value_changes.",
    ]

    changed = (old_hash != new_hash) or ver_changed
    if not changed:
        summary = f"No drift detected between {old_url} and {new_url}."
    else:
        parts = []
        if ver_changed:
            parts.append(f"version {old_ver or 'none'} -> {new_ver or 'none'} ({version_direction})")
        if value_changes:
            parts.append(f"{len(value_changes)} value/feature change(s)")
        if breaking_changes:
            parts.append(f"{len(breaking_changes)} breaking change(s)")
        if added:
            parts.append(f"+{len(added)} section(s)")
        if removed:
            parts.append(f"-{len(removed)} section(s)")
        if modified:
            parts.append(f"~{len(modified)} section(s) modified")
        parts.append(f"token similarity {similarity:.2f}")
        summary = "Cross-URL drift detected: " + ", ".join(parts) + "."

    return DriftReport(
        has_previous_snapshot=True,
        changed=changed,
        comparison_mode="cross_url",
        previous_url=old_url,
        current_url=new_url,
        older_url=old_url,
        newer_url=new_url,
        older_version=old_ver,
        newer_version=new_ver,
        previous_fetched_at=old_fr.modified_at or old_fr.published_at,
        previous_content_hash=old_hash,
        current_content_hash=new_hash,
        previous_version=old_ver,
        current_version=new_ver,
        version_changed=ver_changed,
        version_direction=version_direction,  # type: ignore[arg-type]
        added_sections=added[:20],
        removed_sections=removed[:20],
        modified_sections=modified[:20],
        value_changes=value_changes,
        breaking_changes=breaking_changes,
        deprecations=deprecations,
        similarity=round(similarity, 3),
        confidence=conf,
        limitations=limitations,
        summary=summary,
    )


def compute_drift(
    previous: CachedPage | None,
    *,
    current_clean_text: str,
    current_sections: dict[str, str],
    current_version: str | None,
    current_url: str | None = None,
) -> DriftReport:
    """Compare current extracted content against the previous cached snapshot."""
    cur_hash = hash_content(current_clean_text)
    if previous is None:
        return DriftReport(
            has_previous_snapshot=False,
            changed=False,
            comparison_mode="none",
            current_url=current_url,
            current_content_hash=cur_hash,
            current_version=current_version,
            version_changed=False,
            version_direction="unknown",
            similarity=1.0,
            confidence=0.0,
            limitations=["Only a single snapshot exists; pass compare_url or re-fetch later to measure drift."],
            summary="First snapshot recorded; no prior version to compare.",
        )

    prev_hash = previous.content_hash
    prev_ver = previous.primary_version
    content_changed = prev_hash != cur_hash
    ver_changed = (prev_ver or "") != (current_version or "")

    version_direction = "same"
    if ver_changed:
        pt = _parse_version_tuple(prev_ver)
        ct = _parse_version_tuple(current_version)
        if pt and ct:
            if ct > pt:
                version_direction = "upgrade"
            elif ct < pt:
                version_direction = "downgrade"
            else:
                version_direction = "same"
        elif prev_ver or current_version:
            version_direction = "changed"
        else:
            version_direction = "unknown"

    added, removed, modified = _diff_sections(previous.sections, current_sections)

    prev_toks = set(tokenize(previous.clean_text))
    cur_toks = set(tokenize(current_clean_text))
    if not prev_toks and not cur_toks:
        similarity = 1.0
    else:
        similarity = len(prev_toks & cur_toks) / max(1, len(prev_toks | cur_toks))

    value_changes, breaking_changes, deprecations = (
        _extract_value_changes(
            older_sections=previous.sections,
            newer_sections=current_sections,
            older_url=previous.url,
            newer_url=current_url or previous.url,
        )
        if content_changed or ver_changed
        else ([], [], [])
    )

    changed = content_changed or ver_changed
    if not changed:
        summary = "No drift detected since previous snapshot."
    else:
        parts = []
        if ver_changed:
            parts.append(f"version {prev_ver or 'none'} -> {current_version or 'none'} ({version_direction})")
        if value_changes:
            parts.append(f"{len(value_changes)} value/feature change(s)")
        if added:
            parts.append(f"+{len(added)} section(s)")
        if removed:
            parts.append(f"-{len(removed)} section(s)")
        if modified:
            parts.append(f"~{len(modified)} section(s) modified")
        parts.append(f"token similarity {similarity:.2f}")
        summary = "Drift detected: " + ", ".join(parts) + "."

    return DriftReport(
        has_previous_snapshot=True,
        changed=changed,
        comparison_mode="snapshot",
        previous_url=previous.url,
        current_url=current_url or previous.url,
        older_url=previous.url,
        newer_url=current_url or previous.url,
        older_version=prev_ver,
        newer_version=current_version,
        previous_fetched_at=previous.fetched_at,
        previous_content_hash=prev_hash,
        current_content_hash=cur_hash,
        previous_version=prev_ver,
        current_version=current_version,
        version_changed=ver_changed,
        version_direction=version_direction,  # type: ignore[arg-type]
        added_sections=added[:20],
        removed_sections=removed[:20],
        modified_sections=modified[:20],
        value_changes=value_changes,
        breaking_changes=breaking_changes,
        deprecations=deprecations,
        similarity=round(similarity, 3),
        confidence=0.82 if (prev_ver and current_version) else 0.70,
        limitations=[
            "Value-level changes use deterministic topic-scoped regex/lexical heuristics rather than semantic/NLI diffing.",
            "Snapshot mode compares the same URL across fetches; pass compare_url to diff two distinct versioned URLs.",
        ],
        summary=summary,
    )
