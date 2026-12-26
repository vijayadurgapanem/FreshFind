from freshfind.models import FreshnessInfo, Passage
from freshfind.verify import verify_claim


def _make_passage(url: str, text: str, *, outdated: bool = False, score: float = 0.95) -> Passage:
    return Passage(
        passage_id=f"id_{hash(url)}",
        url=url,
        title=url,
        section_path="Docs",
        text=text,
        char_start=0,
        char_end=len(text),
        token_estimate=20,
        freshness=FreshnessInfo(freshness_score=score, is_likely_outdated=outdated),
    )


def test_verify_supported_with_verbatim_quote():
    p = _make_passage("https://docs.example/v3", "Default HTTP timeout is 60 seconds with 3 retries.")
    verdict, conf, _facts, ev, conflicts, _summary = verify_claim(
        "The default HTTP timeout is 60 seconds.", [p]
    )
    assert verdict == "supported"
    assert conf >= 0.7
    assert ev[0].verified_verbatim is True
    assert ev[0].quote in p.text
    assert not conflicts


def test_verify_contradicted_number_and_negation():
    p1 = _make_passage("https://docs.example/v3", "Default HTTP timeout is 60 seconds.")
    verdict, _conf, _facts, ev, _conflicts, _ = verify_claim(
        "The default HTTP timeout is 15 seconds.", [p1]
    )
    assert verdict == "contradicted"
    assert any("number mismatch" in m for m in ev[0].mismatch_details)

    p2 = _make_passage("https://docs.example/v3", "Static query-string API keys are not supported in v3.0.")
    verdict2, _, _, ev2, _, _ = verify_claim(
        "Static query-string API keys are supported in v3.0.", [p2]
    )
    assert verdict2 == "contradicted"
    assert any("polarity mismatch" in m for m in ev2[0].mismatch_details)


def test_verify_unsupported_claim():
    p = _make_passage("https://docs.example/v3", "EdgeCache uses TinyLFU admission and 300 second TTL.")
    verdict, conf, _facts, _ev, _conflicts, _ = verify_claim(
        "EdgeCache compiles WebAssembly shaders on GPUs.", [p]
    )
    assert verdict == "unsupported"
    assert conf < 0.3


def test_verify_cross_source_conflict_detected():
    fresh_doc = _make_passage("https://docs.example/v4", "The default HTTP timeout in PyRuntime v4.1 is 60 seconds.")
    blog_post = _make_passage("https://blog.example/post", "The default HTTP timeout in PyRuntime v4.1 is 30 seconds.")
    verdict, _conf, _facts, _ev, conflicts, _ = verify_claim(
        "The default HTTP timeout in PyRuntime v4.1 is 60 seconds.",
        [fresh_doc, blog_post],
    )
    assert verdict == "partially_supported"
    assert len(conflicts) >= 1
    assert all(c.kind != "negation" for c in conflicts)
    assert any(c.kind == "number" and "60s" in c.detail and "30s" in c.detail for c in conflicts)


def test_verify_no_spurious_conflict_on_unrelated_same_unit_quote():
    official_timeout = _make_passage("https://docs.example/v4", "The default HTTP timeout in PyRuntime v4.1 is 60 seconds.")
    official_shutdown = _make_passage("https://docs.example/v4", "Graceful shutdown drains in-flight requests for 15 seconds.")
    blog_post = _make_passage("https://blog.example/post", "The default HTTP timeout in PyRuntime v4.1 is 30 seconds.")
    verdict, _conf, _facts, ev, conflicts, _ = verify_claim(
        "The default HTTP timeout in PyRuntime v4.1 is 60 seconds.",
        [official_timeout, official_shutdown, blog_post],
    )
    assert verdict == "partially_supported"
    assert all("15s" not in c.detail for c in conflicts)
    assert all(e.status != "irrelevant" for e in ev)


def test_verify_negation_conflict_classified_as_negation():
    pos = _make_passage("https://docs.example/v4", "Async streaming responses are supported by default in PyRuntime v4.1.")
    neg = _make_passage("https://blog.example/post", "Async streaming responses are not supported by default in PyRuntime v4.1.")
    verdict, _conf, _facts, _ev, conflicts, _ = verify_claim(
        "Async streaming responses are supported by default in PyRuntime v4.1.",
        [pos, neg],
    )
    assert verdict == "partially_supported"
    assert any(c.kind == "negation" for c in conflicts)
