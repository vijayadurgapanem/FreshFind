"""Real-world cross-URL freshness & version-drift evaluation script.

Strictly separate from synthetic bench/corpus and bench/last_report.json.
Uses FreshFind's existing extract_document, analyze_freshness, and compare_documents.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from freshfind.extract import extract_document
from freshfind.freshness import analyze_freshness, compare_documents

EVAL_DIR = Path(__file__).resolve().parent


def main() -> dict:
    manifest = json.loads((EVAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    ref_date = manifest["retrieved_at"]

    docs_by_url = {}
    doc_summaries = []
    for entry in manifest["documents"]:
        html = (EVAL_DIR / entry["file"]).read_text(encoding="utf-8")
        t0 = time.perf_counter()
        doc = extract_document(entry["final_url"], html, content_type=entry["content_type"])
        fr = analyze_freshness(
            url=entry["final_url"],
            title=doc.title,
            html=html,
            clean_text=doc.full_text,
            headers=entry["headers"],
            reference_date=ref_date,
        )
        ms = round((time.perf_counter() - t0) * 1000, 2)
        docs_by_url[entry["url"]] = (entry, doc, fr)
        doc_summaries.append(
            {
                "pair": entry["pair"],
                "role": entry["role"],
                "url": entry["url"],
                "declared_version": entry["declared_version"],
                "detected_primary_version": fr.primary_version,
                "detected_versions": fr.detected_versions,
                "freshness_score": fr.freshness_score,
                "is_likely_outdated": fr.is_likely_outdated,
                "age_days": fr.age_days,
                "date_source": fr.date_source,
                "deprecation_signals": fr.deprecation_signals,
                "raw_tokens": doc.raw_tokens,
                "outline_count": len(doc.outline),
                "extract_ms": ms,
                "hidden_injection_signals": doc.hidden_injection_signals,
                "visible_injection_signals": doc.visible_injection_signals,
            }
        )

    pair_results = []
    for pair in manifest["pairs"]:
        e_old, d_old, f_old = docs_by_url[pair["older_url"]]
        e_new, d_new, f_new = docs_by_url[pair["newer_url"]]
        t0 = time.perf_counter()
        drift = compare_documents(
            url_a=e_old["final_url"],
            title_a=d_old.title,
            clean_text_a=d_old.full_text,
            sections_a=d_old.sections,
            freshness_a=f_old,
            url_b=e_new["final_url"],
            title_b=d_new.title,
            clean_text_b=d_new.full_text,
            sections_b=d_new.sections,
            freshness_b=f_new,
        )
        cmp_ms = round((time.perf_counter() - t0) * 1000, 2)
        pair_results.append(
            {
                "pair_id": pair["id"],
                "declared_older_version": e_old["declared_version"],
                "declared_newer_version": e_new["declared_version"],
                "compare_ms": cmp_ms,
                "drift": drift.model_dump(),
            }
        )

    report = {
        "dataset": "real_world_eval",
        "retrieved_at": ref_date,
        "documents": doc_summaries,
        "comparisons": pair_results,
    }
    (EVAL_DIR / "last_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = main()
    print(json.dumps(res, indent=2))
