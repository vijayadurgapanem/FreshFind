"""Offline reproducible benchmark suite for FreshFind (zero external dependencies).

Measures all three Hack the Flame 2.0 target blockers:
1. Whole-page responses -> token compression ratio, % saved, Passage Recall@k
2. Unsupported claims   -> verification accuracy, F1, verbatim quote fidelity
3. Outdated/drifting    -> outdated detection accuracy & snapshot version-drift precision
Plus p50 / p95 latency across /find, /inspect, and /open.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from freshfind.extract import extract_document
from freshfind.freshness import analyze_freshness, compute_drift
from freshfind.models import FindRequest, InspectRequest, OpenRequest
from freshfind.service import FreshFindEngine

REF_DATE = "2026-12-26T00:00:00Z"

FIND_TASKS = [
    {
        "query": "Acme authentication OAuth2 PKCE rate limit",
        "must_contain": "1200 requests per minute",
        "prefer_url": "https://docs.acme.dev/v3.2/auth",
        "token_budget": 350,
    },
    {
        "query": "PyRuntime default HTTP timeout retries",
        "must_contain": "60 seconds",
        "prefer_url": "https://docs.pyruntime.org/v4.1/config",
        "token_budget": 300,
    },
    {
        "query": "PyRuntime minimum Python version streaming",
        "must_contain": "Python 3.12",
        "prefer_url": "https://docs.pyruntime.org/v4.1/config",
        "token_budget": 300,
    },
    {
        "query": "VectorDB Pro plan monthly price storage",
        "must_contain": "$49",
        "prefer_url": "https://vectordb.io/pricing",
        "token_budget": 300,
    },
    {
        "query": "EdgeCache eviction policy default TTL",
        "must_contain": "300 seconds",
        "prefer_url": "https://edgecache.dev/docs/spec",
        "token_budget": 300,
    },
    {
        "query": "SearchKit deprecated POST /v1/query removed",
        "must_contain": "HTTP 410",
        "prefer_url": "https://api.searchkit.dev/changelog",
        "token_budget": 300,
    },
]

CLAIM_TASKS = [
    {
        "claim": "Acme v3.2 requires OAuth2 Authorization Code Flow with PKCE and rejects static query-string API keys.",
        "expected": "supported",
        "urls": ["https://docs.acme.dev/v3.2/auth"],
    },
    {
        "claim": "Acme v3.2 workspaces receive 1200 requests per minute.",
        "expected": "supported",
        "urls": ["https://docs.acme.dev/v3.2/auth"],
    },
    {
        "claim": "PyRuntime v4.1 requires Python 3.9 or newer.",
        "expected": "contradicted",
        "urls": ["https://docs.pyruntime.org/v4.1/config"],
    },
    {
        "claim": "The default HTTP timeout in PyRuntime v4.1 is 90 seconds.",
        "expected": "contradicted",
        "urls": ["https://docs.pyruntime.org/v4.1/config"],
    },
    {
        "claim": "EdgeCache uses TinyLFU admission with default TTL of 300 seconds.",
        "expected": "supported",
        "urls": ["https://edgecache.dev/docs/spec"],
    },
    {
        "claim": "SearchKit v2.4.0 removed POST /v1/query and returns HTTP 410 Gone.",
        "expected": "supported",
        "urls": ["https://api.searchkit.dev/changelog"],
    },
    {
        "claim": "Acme v3.2 supports GraphQL subscriptions over WebSockets with zero rate limits.",
        "expected": "unsupported",
        "urls": ["https://docs.acme.dev/v3.2/auth"],
    },
    {
        "claim": "VectorDB Cloud Pro plan costs $49 per month with 50 GB storage.",
        "expected": "supported",
        "urls": ["https://vectordb.io/pricing"],
    },
    {
        "claim": "VectorDB Cloud Enterprise plan includes unlimited GPU inference nodes in Antarctica.",
        "expected": "unsupported",
        "urls": ["https://vectordb.io/pricing"],
    },
    {
        "claim": "PyRuntime v4.1 async streaming responses are disabled by default.",
        "expected": "contradicted",
        "urls": ["https://docs.pyruntime.org/v4.1/config"],
    },
    {
        # Cross-source conflict between official v4.1 docs (60s) and community blog (30s)
        "claim": "The default HTTP timeout in PyRuntime v4.1 is 60 seconds.",
        "expected": "partially_supported",
        "urls": [
            "https://docs.pyruntime.org/v4.1/config",
            "https://blog.example.net/pyruntime-tips-2026",
        ],
    },
    {
        "claim": "PyRuntime v2.0 does not support async streaming responses.",
        "expected": "supported",
        "urls": ["https://docs.pyruntime.org/v2.0/config"],
    },
]

OUTDATED_LABELS = {
    "https://docs.acme.dev/legacy/v1.4/auth": True,
    "https://docs.acme.dev/v3.2/auth": False,
    "https://docs.pyruntime.org/v2.0/config": True,
    "https://docs.pyruntime.org/v4.1/config": False,
    "https://vectordb.io/pricing": False,
    "https://edgecache.dev/docs/spec": False,
    "https://api.searchkit.dev/changelog": False,
    "https://blog.example.net/pyruntime-tips-2026": False,
}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


async def run_benchmark() -> dict:
    corpus_dir = ROOT / "bench" / "corpus"
    with tempfile.TemporaryDirectory() as tmp:
        engine = FreshFindEngine(db_path=Path(tmp) / "bench.db", corpus_dir=corpus_dir)
        try:
            # --- 1. Whole-page compression & Recall ---
            find_latencies: list[float] = []
            find_hits = 0
            prefer_url_top1 = 0
            raw_tokens_sum = 0
            ret_tokens_sum = 0
            find_details = []

            for task in FIND_TASKS:
                resp = await engine.find(
                    FindRequest(
                        query=task["query"],
                        mode="corpus",
                        max_results=6,
                        token_budget=task["token_budget"],
                        reference_date=REF_DATE,
                    )
                )
                find_latencies.append(resp.latency_ms)
                raw_tokens_sum += resp.raw_tokens_total
                ret_tokens_sum += resp.tokens_returned
                joined = "\n".join(p.text for p in resp.passages)
                hit = task["must_contain"].lower() in joined.lower()
                if hit:
                    find_hits += 1
                top1_ok = bool(resp.passages and resp.passages[0].url == task["prefer_url"])
                if top1_ok:
                    prefer_url_top1 += 1
                find_details.append(
                    {
                        "query": task["query"],
                        "hit": hit,
                        "top1_fresh_url": top1_ok,
                        "top1_url": resp.passages[0].url if resp.passages else None,
                        "raw_tokens": resp.raw_tokens_total,
                        "returned_tokens": resp.tokens_returned,
                        "compression_ratio": resp.compression_ratio,
                        "latency_ms": resp.latency_ms,
                    }
                )

            avg_compression = round(raw_tokens_sum / max(1, ret_tokens_sum), 2)
            tokens_saved_pct = round((1.0 - ret_tokens_sum / max(1, raw_tokens_sum)) * 100.0, 1)

            # --- 2. Claim verification ---
            inspect_latencies: list[float] = []
            claim_correct = 0
            quotes_total = 0
            quotes_verbatim = 0
            claim_details = []

            for task in CLAIM_TASKS:
                resp = await engine.inspect(
                    InspectRequest(
                        claim=task["claim"],
                        urls=task["urls"],
                        mode="corpus",
                        reference_date=REF_DATE,
                    )
                )
                inspect_latencies.append(resp.latency_ms)
                ok = resp.verdict == task["expected"]
                if ok:
                    claim_correct += 1
                for ev in resp.evidence:
                    quotes_total += 1
                    if ev.verified_verbatim:
                        quotes_verbatim += 1
                claim_details.append(
                    {
                        "claim": task["claim"],
                        "expected": task["expected"],
                        "actual": resp.verdict,
                        "correct": ok,
                        "confidence": resp.confidence,
                        "conflicts": len(resp.conflicts),
                        "latency_ms": resp.latency_ms,
                    }
                )

            # --- 3. Outdated detection & /open drift ---
            open_latencies: list[float] = []
            outdated_correct = 0
            tp = fp = tn = fn = 0
            for url, expected_outdated in OUTDATED_LABELS.items():
                resp = await engine.open(
                    OpenRequest(
                        url=url,
                        query="configuration timeout auth pricing ttl",
                        max_tokens=250,
                        mode="corpus",
                        reference_date=REF_DATE,
                    )
                )
                open_latencies.append(resp.latency_ms)
                pred = resp.freshness.is_likely_outdated
                if pred == expected_outdated:
                    outdated_correct += 1
                if pred and expected_outdated:
                    tp += 1
                elif pred and not expected_outdated:
                    fp += 1
                elif not pred and not expected_outdated:
                    tn += 1
                else:
                    fn += 1

            # Snapshot version drift check (v3.2 -> v3.5)
            prev_page = engine.cache.get_latest_snapshot("https://docs.acme.dev/v3.2/auth")
            v35_html = """<!DOCTYPE html><html><head><title>Acme Auth Guide v3.5</title>
            <meta name="version" content="3.5.0">
            <meta property="article:modified_time" content="2026-12-26T00:00:00Z"></head>
            <body><main><h1>Acme Authentication Guide v3.5</h1>
            <p>Last updated: December 26, 2026. Current release is v3.5.0.</p>
            <h2>OAuth2 PKCE Flow</h2>
            <p>Acme v3.5 requires OAuth2 Authorization Code Flow with PKCE and DPoP sender-constrained tokens.</p>
            <h2>Passkey Federation</h2>
            <p>Added WebAuthn passkey federation for interactive enterprise SSO flows.</p>
            </main></body></html>"""
            doc_v35 = extract_document("https://docs.acme.dev/v3.2/auth", v35_html)
            drift = compute_drift(
                prev_page,
                current_clean_text=doc_v35.full_text,
                current_sections=doc_v35.sections,
                current_version=analyze_freshness(
                    url="https://docs.acme.dev/v3.2/auth",
                    title=doc_v35.title,
                    html=v35_html,
                    clean_text=doc_v35.full_text,
                    reference_date=REF_DATE,
                ).primary_version,
            )

            report = {
                "blocker_1_extraction": {
                    "tasks": len(FIND_TASKS),
                    "fact_recall": round(find_hits / len(FIND_TASKS), 3),
                    "top1_fresh_url_accuracy": round(prefer_url_top1 / len(FIND_TASKS), 3),
                    "raw_tokens_total": raw_tokens_sum,
                    "returned_tokens_total": ret_tokens_sum,
                    "compression_ratio": avg_compression,
                    "tokens_saved_pct": tokens_saved_pct,
                    "details": find_details,
                },
                "blocker_2_verification": {
                    "tasks": len(CLAIM_TASKS),
                    "accuracy": round(claim_correct / len(CLAIM_TASKS), 3),
                    "correct": claim_correct,
                    "quotes_total": quotes_total,
                    "verbatim_quote_fidelity": round(quotes_verbatim / max(1, quotes_total), 3),
                    "details": claim_details,
                },
                "blocker_3_freshness_drift": {
                    "docs": len(OUTDATED_LABELS),
                    "outdated_accuracy": round(outdated_correct / len(OUTDATED_LABELS), 3),
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "drift_test": {
                        "changed": drift.changed,
                        "version_changed": drift.version_changed,
                        "previous_version": drift.previous_version,
                        "current_version": drift.current_version,
                        "version_direction": drift.version_direction,
                        "added_sections": len(drift.added_sections),
                        "removed_sections": len(drift.removed_sections),
                        "modified_sections": len(drift.modified_sections),
                        "summary": drift.summary,
                    },
                },
                "latency_ms": {
                    "find_p50": percentile(find_latencies, 50),
                    "find_p95": percentile(find_latencies, 95),
                    "inspect_p50": percentile(inspect_latencies, 50),
                    "inspect_p95": percentile(inspect_latencies, 95),
                    "open_p50": percentile(open_latencies, 50),
                    "open_p95": percentile(open_latencies, 95),
                },
            }
            return report
        finally:
            engine.close()


if __name__ == "__main__":
    t_start = time.perf_counter()
    res = asyncio.run(run_benchmark())
    res["total_bench_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    out_path = ROOT / "bench" / "last_report.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
