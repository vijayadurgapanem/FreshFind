"""Pydantic data models for FreshFind APIs and internal pipelines."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class FreshnessInfo(BaseModel):
    published_at: str | None = None
    modified_at: str | None = None
    last_modified_header: str | None = None
    etag: str | None = None
    detected_versions: list[str] = Field(default_factory=list)
    primary_version: str | None = None
    deprecation_signals: list[str] = Field(default_factory=list)
    staleness_signals: list[str] = Field(default_factory=list)
    freshness_score: float = Field(default=0.5, ge=0.0, le=1.0)
    age_days: int | None = None
    is_likely_outdated: bool = False
    date_source: str | None = None
    reference_date: str | None = None


class DriftValueChange(BaseModel):
    kind: Literal[
        "numeric",
        "timeout",
        "runtime_version",
        "endpoint",
        "auth",
        "config_default",
        "deprecation",
        "version",
    ]
    topic: str
    section_old: str | None = None
    section_new: str | None = None
    old_value: str
    new_value: str
    breaking: bool = False
    excerpt_old: str
    excerpt_new: str
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    detail: str


class DriftBreakingChange(BaseModel):
    kind: Literal[
        "removed_endpoint",
        "added_endpoint",
        "auth_change",
        "runtime_bump",
        "deprecation",
        "removed_section",
        "config_default",
        "timeout",
        "numeric",
    ]
    severity: Literal["high", "medium", "low"] = "medium"
    detail: str
    source_url: str | None = None
    excerpt: str


class DriftReport(BaseModel):
    has_previous_snapshot: bool = False
    changed: bool = False
    comparison_mode: Literal["snapshot", "cross_url", "none"] = "none"
    previous_url: str | None = None
    current_url: str | None = None
    older_url: str | None = None
    newer_url: str | None = None
    older_version: str | None = None
    newer_version: str | None = None
    previous_fetched_at: str | None = None
    previous_content_hash: str | None = None
    current_content_hash: str | None = None
    previous_version: str | None = None
    current_version: str | None = None
    version_changed: bool = False
    version_direction: Literal["upgrade", "downgrade", "changed", "same", "unknown"] = "unknown"
    added_sections: list[str] = Field(default_factory=list)
    removed_sections: list[str] = Field(default_factory=list)
    modified_sections: list[str] = Field(default_factory=list)
    value_changes: list[DriftValueChange] = Field(default_factory=list)
    breaking_changes: list[DriftBreakingChange] = Field(default_factory=list)
    deprecations: list[str] = Field(default_factory=list)
    similarity: float = 1.0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    limitations: list[str] = Field(default_factory=list)
    summary: str = "First snapshot recorded; no prior version to compare."


class Passage(BaseModel):
    passage_id: str
    url: str
    title: str
    section_path: str
    text: str
    char_start: int
    char_end: int
    token_estimate: int
    score: float = 0.0
    bm25_score: float = 0.0
    phrase_bonus: float = 0.0
    heading_bonus: float = 0.0
    version_match_bonus: float = 0.0
    freshness_score: float = 0.5
    freshness: FreshnessInfo | None = None
    source_kind: Literal["page", "search_snippet"] = "page"


class OutlineItem(BaseModel):
    level: int
    heading: str
    section_path: str
    char_start: int
    char_end: int
    token_estimate: int


class RelatedLink(BaseModel):
    url: str
    title: str


class SearchCandidate(BaseModel):
    url: str
    title: str
    snippet: str = ""
    rank: int = 0
    provider: str = "unknown"
    published_at: str | None = None
    raw_html: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)


class FindRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["auto", "live", "corpus"] = "auto"
    max_results: int = Field(default=6, ge=1, le=20)
    token_budget: int = Field(default=800, ge=50, le=8000)
    max_passages_per_page: int = Field(default=2, ge=1, le=10)
    prefer_fresh: bool = True
    target_version: str | None = None
    role: str | None = None
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    corpus_dir: str | None = None
    reference_date: str | None = None


class FindResponse(BaseModel):
    query: str
    provider: str
    mode: str
    passages: list[Passage] = Field(default_factory=list)
    sources_considered: int = 0
    sources_fetched: int = 0
    cache_hits: int = 0
    raw_tokens_total: int = 0
    tokens_returned: int = 0
    compression_ratio: float = 1.0
    tokens_saved_pct: float = 0.0
    outdated_sources_flagged: list[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class InlinePassage(BaseModel):
    url: str = "inline://source"
    title: str = "Inline Source"
    section_path: str = "Root"
    text: str
    freshness: FreshnessInfo | None = None


class EvidenceItem(BaseModel):
    url: str
    title: str
    section_path: str
    quote: str
    char_start: int
    char_end: int
    status: Literal["supports", "partially_supports", "contradicts", "irrelevant"]
    score: float
    matched_terms: list[str] = Field(default_factory=list)
    matched_numbers: list[str] = Field(default_factory=list)
    matched_versions: list[str] = Field(default_factory=list)
    mismatch_details: list[str] = Field(default_factory=list)
    verified_verbatim: bool = False
    freshness: FreshnessInfo | None = None


class ConflictItem(BaseModel):
    kind: Literal["version", "number", "date", "negation", "claim_conflict"]
    source_a: str
    value_a: str
    source_b: str
    value_b: str
    detail: str


class InspectRequest(BaseModel):
    claim: str = Field(..., min_length=1, max_length=2000)
    urls: list[str] = Field(default_factory=list)
    passages: list[InlinePassage] = Field(default_factory=list)
    query: str | None = None
    mode: Literal["auto", "live", "corpus"] = "auto"
    max_results: int = Field(default=6, ge=1, le=20)
    token_budget: int = Field(default=1000, ge=50, le=8000)
    corpus_dir: str | None = None
    reference_date: str | None = None


class InspectResponse(BaseModel):
    claim: str
    verdict: Literal["supported", "partially_supported", "contradicted", "unsupported"]
    confidence: float = Field(ge=0.0, le=1.0)
    atomic_facts: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    conflicts: list[ConflictItem] = Field(default_factory=list)
    summary: str
    sources_checked: int = 0
    raw_tokens_total: int = 0
    tokens_returned: int = 0
    compression_ratio: float = 1.0
    prompt_injection_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class OpenRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)
    compare_url: str | None = Field(default=None, max_length=2048)
    query: str | None = None
    section: str | None = None
    max_tokens: int = Field(default=800, ge=50, le=8000)
    check_drift: bool = True
    force_refresh: bool = False
    prefer_fresh: bool = True
    role: str | None = None
    mode: Literal["auto", "live", "corpus"] = "auto"
    corpus_dir: str | None = None
    reference_date: str | None = None


class OpenResponse(BaseModel):
    url: str
    title: str
    status_code: int
    cache_hit: bool = False
    content_type: str = "text/html"
    raw_tokens_total: int = 0
    tokens_returned: int = 0
    compression_ratio: float = 1.0
    tokens_saved_pct: float = 0.0
    passages: list[Passage] = Field(default_factory=list)
    outline: list[OutlineItem] = Field(default_factory=list)
    related_links: list[RelatedLink] = Field(default_factory=list)
    freshness: FreshnessInfo
    drift: DriftReport
    prompt_injection_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    cache_pages: int
    cache_snapshots: int
    corpus_available: bool
    corpus_docs: int
    default_mode: str
    providers_configured: list[str]
