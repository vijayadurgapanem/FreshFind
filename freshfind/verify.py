"""Claim-to-source evidence verification with verbatim quote anchoring & conflict detection."""

from __future__ import annotations

import re
from typing import Any

from .extract import SENTENCE_SPLIT_RE, VERSION_RE, tokenize
from .models import ConflictItem, EvidenceItem, Passage

NEGATION_RE = re.compile(
    r"\b(?:not|never|no longer|cannot|can't|won't|isn't|aren't|doesn't|don't|didn't|"
    r"without|disabled|unsupported|removed|deprecated|prohibited|forbidden|discontinued|"
    r"reject|rejects|rejected|denied|denies|blocked|blocks|refuses|refused)\b",
    re.IGNORECASE,
)
NUMBER_UNIT_RE = re.compile(
    r"(?<![.\w])(\$)?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|ms|s|sec|seconds?|min|minutes?|hours?|days?|mb|gb|kb|tb|x|fps|tokens?|reqs?|requests?|dollars?)?\b",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

UNIT_NORM = {
    "s": "s", "sec": "s", "second": "s", "seconds": "s",
    "ms": "ms",
    "min": "min", "minute": "min", "minutes": "min",
    "hour": "hour", "hours": "hour",
    "day": "day", "days": "day",
    "kb": "kb", "mb": "mb", "gb": "gb", "tb": "tb",
    "%": "%",
    "token": "token", "tokens": "token",
    "req": "req", "reqs": "req", "request": "req", "requests": "req",
    "$": "$", "dollar": "$", "dollars": "$",
    "x": "x", "fps": "fps",
}


def _norm_number(num_str: str) -> str:
    cleaned = num_str.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned


def _norm_version(ver: str) -> str:
    v = ver.lower().lstrip("v")
    return v


def _extract_numbers(text: str, exclude_versions: set[str], exclude_years: set[str]) -> list[tuple[str, str]]:
    """Return list of (number, normalized_unit) excluding version fragments and years."""
    masked = VERSION_RE.sub(" ", text)
    results: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in NUMBER_UNIT_RE.finditer(masked):
        prefix_sym = m.group(1) or ""
        raw_num = _norm_number(m.group(2))
        trailing_unit = m.group(3) or ""
        if raw_num in exclude_years and not prefix_sym and not trailing_unit:
            continue
        if raw_num in exclude_versions:
            continue
        unit_raw = prefix_sym or trailing_unit
        unit = UNIT_NORM.get(unit_raw.lower(), unit_raw.lower())
        pair = (raw_num, unit)
        if pair not in seen:
            seen.add(pair)
            results.append(pair)
    return results


def _has_negation(text: str) -> bool:
    return bool(NEGATION_RE.search(text))


def decompose_claim(claim: str) -> dict[str, Any]:
    versions = sorted({_norm_version(v) for v in VERSION_RE.findall(claim)})
    years = sorted(set(YEAR_RE.findall(claim)))
    numbers = _extract_numbers(claim, set(versions), set(years))
    terms = list(dict.fromkeys(tokenize(claim)))
    # Keep non-numeric content terms for topic overlap
    core_terms = [t for t in terms if not re.fullmatch(r"v?\d+(?:\.\d+)*", t)]
    negated = _has_negation(claim)
    return {
        "terms": terms,
        "core_terms": core_terms,
        "versions": versions,
        "years": years,
        "numbers": [{"value": v, "unit": u} for v, u in numbers],
        "negated": negated,
    }


def _split_candidate_sentences(text: str) -> list[tuple[str, int, int]]:
    """Return verbatim (sentence, start, end) spans inside text."""
    spans: list[tuple[str, int, int]] = []
    # Respect line breaks too (tables / bullet lists)
    cursor = 0
    for line in text.splitlines(keepends=True):
        stripped_line = line.strip()
        if not stripped_line:
            cursor += len(line)
            continue
        line_start = text.find(stripped_line, cursor)
        if line_start == -1:
            line_start = cursor
        parts = SENTENCE_SPLIT_RE.split(stripped_line)
        local_pos = line_start
        for part in parts:
            p = part.strip()
            if not p:
                continue
            idx = text.find(p, local_pos)
            if idx == -1:
                idx = line_start
            end = idx + len(p)
            spans.append((text[idx:end], idx, end))
            local_pos = end
        cursor += len(line)
    if not spans and text.strip():
        t = text.strip()
        idx = text.find(t)
        spans.append((t, idx, idx + len(t)))
    return spans


def _score_sentence(
    sentence: str,
    facts: dict[str, Any],
    context_text: str = "",
) -> tuple[float, list[str], list[str], list[str], list[str], str]:
    """Compare one verbatim sentence against atomic claim facts (with optional heading/title context)."""
    core_terms: list[str] = facts["core_terms"]
    claim_versions: set[str] = set(facts["versions"])
    claim_years: set[str] = set(facts["years"])
    claim_nums: list[tuple[str, str]] = [(n["value"], n["unit"]) for n in facts["numbers"]]
    claim_neg: bool = facts["negated"]

    s_tokens = set(tokenize(sentence))
    ctx_tokens = set(tokenize(context_text)) if context_text else set()
    all_tokens = s_tokens | ctx_tokens
    direct_hits = [t for t in core_terms if t in s_tokens]
    matched_terms = [t for t in core_terms if t in all_tokens]
    # Direct sentence match carries full weight; title/section context only fills in framing terms
    # when the sentence itself already matches at least one core term or numeric/version fact.
    direct_cov = len(direct_hits) / max(1, len(core_terms)) if core_terms else 0.0
    combined_cov = len(matched_terms) / max(1, len(core_terms)) if core_terms else 0.0
    term_coverage = combined_cov if (direct_hits or s_tokens) and direct_cov >= 0.12 else direct_cov

    # Versions
    s_versions = {_norm_version(v) for v in VERSION_RE.findall(sentence)}
    matched_versions = sorted(claim_versions & s_versions)
    unmatched_claim_versions = sorted(claim_versions - s_versions)
    mismatched_versions = sorted(s_versions - claim_versions) if claim_versions else []
    version_conflicts: list[str] = []
    for uv in unmatched_claim_versions:
        uv_major = uv.split(".", 1)[0]
        same_major = [sv for sv in mismatched_versions if sv.split(".", 1)[0] == uv_major]
        if same_major:
            version_conflicts.append(f"claim={uv} vs source={same_major[0]}")

    # Years
    s_years = set(YEAR_RE.findall(sentence))
    matched_years = sorted(claim_years & s_years)
    mismatched_years = sorted(s_years - claim_years) if claim_years else []

    # Numbers
    s_nums = _extract_numbers(sentence, s_versions, s_years)
    s_num_values = {v for v, _ in s_nums}
    matched_numbers: list[str] = []
    missing_numbers: list[str] = []
    conflicting_numbers: list[str] = []

    for cv, cu in claim_nums:
        exact_match = any(sv == cv and (not cu or not su or su == cu) for sv, su in s_nums)
        if exact_match:
            matched_numbers.append(f"{cv}{cu}")
        else:
            # Look for a different number with the same unit (strong contradiction signal!)
            same_unit_diff = [f"{sv}{su}" for sv, su in s_nums if cu and su == cu and sv != cv]
            if same_unit_diff:
                conflicting_numbers.append(f"claim={cv}{cu} vs source={same_unit_diff[0]}")
            elif not cu and s_num_values and term_coverage >= 0.5:
                other = next(iter(sorted(s_num_values)))
                conflicting_numbers.append(f"claim={cv} vs source={other}")
            else:
                missing_numbers.append(f"{cv}{cu}")

    s_neg = _has_negation(sentence)
    neg_conflict = (claim_neg != s_neg) and term_coverage >= 0.55

    mismatch_details: list[str] = []
    if version_conflicts:
        mismatch_details.append(f"version mismatch: {', '.join(version_conflicts)}")
    elif claim_versions and not matched_versions and mismatched_versions:
        mismatch_details.append(
            f"version mismatch: claim={sorted(claim_versions)} vs source={mismatched_versions}"
        )
    if claim_years and not matched_years and mismatched_years:
        mismatch_details.append(
            f"year mismatch: claim={sorted(claim_years)} vs source={mismatched_years}"
        )
    for c in conflicting_numbers:
        mismatch_details.append(f"number mismatch: {c}")
    if neg_conflict:
        mismatch_details.append(
            f"polarity mismatch: claim_negated={claim_neg} vs source_negated={s_neg}"
        )

    # Compute relevance score
    fact_total = len(claim_versions) + len(claim_years) + len(claim_nums)
    fact_hits = len(matched_versions) + len(matched_years) + len(matched_numbers)
    fact_ratio = (fact_hits / fact_total) if fact_total > 0 else term_coverage

    relevance = term_coverage * 0.65 + fact_ratio * 0.35
    if mismatch_details and term_coverage >= 0.45:
        relevance = max(relevance, term_coverage * 0.85)

    # Determine status
    has_strong_contradiction = bool(
        term_coverage >= 0.45
        and (
            bool(version_conflicts)
            or (claim_versions and not matched_versions and mismatched_versions)
            or conflicting_numbers
            or (claim_years and not matched_years and mismatched_years)
            or neg_conflict
        )
    )

    if term_coverage < 0.35 and fact_hits == 0:
        status = "irrelevant"
    elif has_strong_contradiction:
        status = "contradicts"
    elif (term_coverage >= 0.60 and (fact_total == 0 or fact_hits == fact_total)) or (
        fact_total >= 2 and fact_hits == fact_total and term_coverage >= 0.45
    ):
        status = "supports"
    elif term_coverage >= 0.40 and (fact_hits > 0 or len(matched_terms) >= 2):
        status = "partially_supports"
    else:
        status = "irrelevant"

    return relevance, matched_terms, matched_numbers, matched_versions, mismatch_details, status


def _quote_topic_tokens(text: str) -> set[str]:
    """Content tokens excluding version numbers and bare numeric values for topic alignment."""
    masked = VERSION_RE.sub(" ", text)
    return {
        t
        for t in tokenize(masked)
        if not re.fullmatch(r"\d+(?:\.\d+)*", t) and t not in {"default", "value", "seconds", "second", "minutes", "minute", "hours", "hour", "days", "day"}
    }


def _classify_conflict_kind(contra_item: EvidenceItem) -> str:
    joined = " ".join(contra_item.mismatch_details).lower()
    if "polarity mismatch" in joined:
        return "negation"
    if "number mismatch" in joined:
        return "number"
    if "version mismatch" in joined:
        return "version"
    if "year mismatch" in joined:
        return "date"
    return "claim_conflict"


def _detect_cross_source_conflicts(evidence: list[EvidenceItem], claim_facts: dict[str, Any] | None = None) -> list[ConflictItem]:
    conflicts: list[ConflictItem] = []
    # Only compare substantive evidence items (supports / contradicts, or high-overlap partials)
    claim_core = {t for t in (claim_facts or {}).get("core_terms", []) if len(t) > 2}
    relevant = [
        e
        for e in evidence
        if e.status in ("supports", "contradicts")
        or (
            e.status == "partially_supports"
            and claim_core
            and len(claim_core & _quote_topic_tokens(e.quote)) / max(1, len(claim_core)) >= 0.5
        )
    ]
    if len(relevant) < 2:
        return conflicts

    seen_pairs: set[tuple[str, str, str]] = set()
    numeric_pairs_emitted: set[tuple[str, str]] = set()

    for i in range(len(relevant)):
        for j in range(i + 1, len(relevant)):
            a, b = relevant[i], relevant[j]
            if a.url == b.url:
                continue
            pair_urls = tuple(sorted((a.url, b.url)))
            ta = _quote_topic_tokens(a.quote)
            tb = _quote_topic_tokens(b.quote)
            shared_topic = ta & tb
            topic_jaccard = len(shared_topic) / max(1, len(ta | tb))

            # Version conflict across sources (only when talking about the same topic)
            va = {_norm_version(v) for v in VERSION_RE.findall(a.quote)}
            vb = {_norm_version(v) for v in VERSION_RE.findall(b.quote)}
            if va and vb and va != vb and not (va & vb) and (topic_jaccard >= 0.25 or len(shared_topic) >= 2):
                key = ("version", pair_urls[0], pair_urls[1])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    conflicts.append(
                        ConflictItem(
                            kind="version",
                            source_a=a.url,
                            value_a=", ".join(sorted(va)),
                            source_b=b.url,
                            value_b=", ".join(sorted(vb)),
                            detail=f"Conflicting versions cited: {sorted(va)} vs {sorted(vb)}.",
                        )
                    )

            # Number-with-unit conflict across sources (require equivalent topic, NOT just shared unit!)
            if topic_jaccard >= 0.30 or (claim_core and len(shared_topic & claim_core) >= 2):
                na = _extract_numbers(a.quote, va, set(YEAR_RE.findall(a.quote)))
                nb = _extract_numbers(b.quote, vb, set(YEAR_RE.findall(b.quote)))
                for av, au in na:
                    for bv, bu in nb:
                        if au and bu and au == bu and av != bv:
                            key = ("number", pair_urls[0], pair_urls[1])
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                numeric_pairs_emitted.add(pair_urls)
                                conflicts.append(
                                    ConflictItem(
                                        kind="number",
                                        source_a=a.url,
                                        value_a=f"{av}{au}",
                                        source_b=b.url,
                                        value_b=f"{bv}{bu}",
                                        detail=f"Conflicting {au} values on matching topic across sources: {av}{au} vs {bv}{bu}.",
                                    )
                                )

            # Direct supports vs contradicts disagreement — classify by root cause, NOT hardcoded 'negation'
            if {a.status, b.status} == {"supports", "contradicts"}:
                contra_item = b if b.status == "contradicts" else a
                kind = _classify_conflict_kind(contra_item)
                if kind == "number" and pair_urls in numeric_pairs_emitted:
                    continue
                if kind == "version" and ("version", pair_urls[0], pair_urls[1]) in seen_pairs:
                    continue
                key = (kind, pair_urls[0], pair_urls[1])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    reason = "; ".join(contra_item.mismatch_details) if contra_item.mismatch_details else "sources disagree"
                    conflicts.append(
                        ConflictItem(
                            kind=kind,  # type: ignore[arg-type]
                            source_a=a.url,
                            value_a=a.status,
                            source_b=b.url,
                            value_b=b.status,
                            detail=f"Sources disagree ({kind}): {a.url} ({a.status}) vs {b.url} ({b.status}) — {reason}.",
                        )
                    )
    return conflicts


def verify_claim(claim: str, passages: list[Passage]) -> tuple[str, float, dict[str, Any], list[EvidenceItem], list[ConflictItem], str]:
    """Verify claim against candidate passages with verbatim quote anchoring."""
    facts = decompose_claim(claim)
    evidence: list[EvidenceItem] = []

    for p in passages:
        best_tuple = None
        best_key = (-1, -1.0)
        spans = _split_candidate_sentences(p.text)
        # Also evaluate 2-sentence adjacent windows for claims spanning two sentences
        candidate_windows = list(spans)
        for idx in range(len(spans) - 1):
            s1, st1, _ = spans[idx]
            _, _, en2 = spans[idx + 1]
            combo = p.text[st1:en2]
            if len(combo) <= 450:
                candidate_windows.append((combo, st1, en2))

        # Within a single passage, exact support (e.g. the matching Pro row of a pricing table)
        # beats a mismatch against another row (e.g. the Free row).
        status_priority = {"supports": 4, "contradicts": 3, "partially_supports": 2, "irrelevant": 0}
        # Give table rows and short list items their title + section header context
        ctx_text = f"{p.title} {p.section_path}"
        for sent, rel_start, rel_end in candidate_windows:
            row_ctx = ctx_text if ("|" in sent or len(sent) < 80) else ""
            score, m_terms, m_nums, m_vers, mismatches, status = _score_sentence(sent, facts, context_text=row_ctx)
            key = (status_priority[status], score)
            if key > best_key:
                best_key = key
                best_tuple = (sent, rel_start, rel_end, score, m_terms, m_nums, m_vers, mismatches, status)

        if best_tuple is None:
            continue
        sent, rel_start, rel_end, score, m_terms, m_nums, m_vers, mismatches, status = best_tuple
        if status == "irrelevant" and score < 0.25:
            continue

        # Verify verbatim substring inside passage
        verified = p.text[rel_start:rel_end] == sent
        if not verified:
            found = p.text.find(sent)
            if found != -1:
                rel_start = found
                rel_end = found + len(sent)
                verified = True

        evidence.append(
            EvidenceItem(
                url=p.url,
                title=p.title,
                section_path=p.section_path,
                quote=sent,
                char_start=p.char_start + rel_start,
                char_end=p.char_start + rel_end,
                status=status,  # type: ignore[arg-type]
                score=round(min(1.0, score), 3),
                matched_terms=m_terms,
                matched_numbers=m_nums,
                matched_versions=m_vers,
                mismatch_details=mismatches,
                verified_verbatim=verified,
                freshness=p.freshness,
            )
        )

    evidence.sort(
        key=lambda e: (
            {"supports": 3, "contradicts": 3, "partially_supports": 2, "irrelevant": 0}[e.status],
            e.freshness.freshness_score if e.freshness else 0.5,
            e.score,
        ),
        reverse=True,
    )

    conflicts = _detect_cross_source_conflicts(evidence, facts)

    # Drop trailing irrelevant entries when substantive evidence exists
    substantive = [e for e in evidence if e.status != "irrelevant"]
    if substantive:
        evidence = substantive

    # Freshness-aware verdict aggregation
    supports = [e for e in evidence if e.status == "supports"]
    contradicts = [e for e in evidence if e.status == "contradicts"]
    partials = [e for e in evidence if e.status == "partially_supports"]

    fresh_supports = [e for e in supports if not (e.freshness and e.freshness.is_likely_outdated)]
    fresh_contradicts = [e for e in contradicts if not (e.freshness and e.freshness.is_likely_outdated)]

    if fresh_contradicts and not fresh_supports:
        verdict = "contradicted"
        confidence = min(0.95, 0.55 + 0.35 * max(e.score for e in fresh_contradicts))
        summary = f"Contradicted by {len(fresh_contradicts)} current source(s): {fresh_contradicts[0].mismatch_details or ['conflicts with verbatim quote']}."
    elif fresh_supports and not fresh_contradicts:
        verdict = "supported"
        confidence = min(0.96, 0.55 + 0.35 * max(e.score for e in fresh_supports) + 0.05 * min(2, len(fresh_supports) - 1))
        summary = f"Supported by {len(fresh_supports)} current source(s) with verified verbatim quotes."
        if contradicts:
            summary += f" Note: {len(contradicts)} outdated source(s) disagree."
    elif supports and contradicts:
        # Both fresh support and fresh contradiction exist -> partially_supported / conflict flagged
        verdict = "partially_supported"
        confidence = round(0.45 + 0.15 * max(e.score for e in supports), 3)
        summary = f"Conflicting evidence: {len(supports)} source(s) support and {len(contradicts)} contradict the claim."
    elif contradicts and not supports:
        verdict = "contradicted"
        confidence = min(0.88, 0.50 + 0.30 * max(e.score for e in contradicts))
        summary = f"Contradicted by {len(contradicts)} source(s)."
    elif supports:
        verdict = "supported"
        confidence = min(0.82, 0.48 + 0.30 * max(e.score for e in supports))
        summary = f"Supported by {len(supports)} source(s), though freshness warnings apply."
    elif partials:
        verdict = "partially_supported"
        confidence = min(0.75, 0.35 + 0.35 * max(e.score for e in partials))
        summary = f"Partially supported by {len(partials)} source(s); not all claim facts are directly verified."
    else:
        verdict = "unsupported"
        confidence = 0.15
        summary = "No retrieved source contains sufficient verbatim evidence to verify this claim."

    return verdict, round(confidence, 3), facts, evidence[:8], conflicts, summary
