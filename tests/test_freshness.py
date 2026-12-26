from freshfind.cache import FreshFindCache
from freshfind.extract import extract_document
from freshfind.freshness import analyze_freshness, compare_documents, compute_drift


def test_freshness_detects_deprecated_old_page():
    html = """
    <html>
      <head>
        <title>Old API v1.2</title>
        <meta name="version" content="1.2.0">
        <meta property="article:modified_time" content="2022-01-10T00:00:00Z">
      </head>
      <body><main>
        <h1>Old API v1.2</h1>
        <p>This page is deprecated and no longer maintained. Superseded by v3.0.</p>
      </main></body>
    </html>
    """
    doc = extract_document("https://example.com/legacy/v1.2/api", html)
    info = analyze_freshness(
        url="https://example.com/legacy/v1.2/api",
        title=doc.title,
        html=html,
        clean_text=doc.full_text,
        reference_date="2026-12-26T00:00:00Z",
    )
    assert info.is_likely_outdated is True
    assert info.primary_version == "1.2.0"
    assert any("deprecated" in s for s in info.deprecation_signals)
    assert info.freshness_score < 0.30


def test_freshness_detects_current_jsonld_page():
    html = """
    <html>
      <head>
        <title>Current API v3.4</title>
        <script type="application/ld+json">
          {"@type": "TechArticle", "datePublished": "2026-06-01T00:00:00Z", "dateModified": "2026-12-15T00:00:00Z"}
        </script>
      </head>
      <body><main><h1>Current API v3.4</h1><p>Active production release.</p></main></body>
    </html>
    """
    doc = extract_document("https://example.com/v3.4/api", html)
    info = analyze_freshness(
        url="https://example.com/v3.4/api",
        title=doc.title,
        html=html,
        clean_text=doc.full_text,
        reference_date="2026-12-26T00:00:00Z",
    )
    assert info.is_likely_outdated is False
    assert info.freshness_score >= 0.90
    assert info.date_source == "json-ld:dateModified"
    assert info.age_days == 11


def test_snapshot_drift_upgrade_and_sections(tmp_path):
    cache = FreshFindCache(tmp_path / "drift.db")
    try:
        v1 = "<html><body><main><h1>Docs v2.0</h1><h2>Auth</h2><p>API keys.</p><h2>Old</h2><p>Legacy.</p></main></body></html>"
        d1 = extract_document("https://example.com/docs", v1)
        cache.save_page(
            url="https://example.com/docs",
            status_code=200,
            content_type="text/html",
            etag='"v2"',
            last_modified=None,
            title=d1.title,
            clean_text=d1.full_text,
            primary_version="2.0.0",
            sections=d1.sections,
            freshness={},
        )
        prev = cache.get_latest_snapshot("https://example.com/docs")

        v2 = "<html><body><main><h1>Docs v3.1</h1><h2>Auth</h2><p>OAuth2 PKCE.</p><h2>DPoP</h2><p>New.</p></main></body></html>"
        d2 = extract_document("https://example.com/docs", v2)
        drift = compute_drift(
            prev,
            current_clean_text=d2.full_text,
            current_sections=d2.sections,
            current_version="3.1.0",
        )
        assert drift.has_previous_snapshot is True
        assert drift.changed is True
        assert drift.version_changed is True
        assert drift.version_direction == "upgrade"
        assert any("DPoP" in s for s in drift.added_sections)
        assert any("Old" in s for s in drift.removed_sections)
        assert any("Auth" in s for s in drift.modified_sections)
    finally:
        cache.close()


def test_cross_url_drift_endpoints_deprecations_and_unit_scoping():
    old_html = """
    <html><head><title>API Docs v1.0</title><meta name="version" content="1.0.0">
    <meta property="article:modified_time" content="2023-01-01T00:00:00Z"></head>
    <body><main>
      <h1>API Docs v1.0</h1>
      <p>This guide is deprecated and no longer maintained.</p>
      <h2>Requirements</h2>
      <p>Requires Python 3.9 or newer.</p>
      <h2>Endpoints</h2>
      <p>Send queries to POST /v1/query for search results.</p>
      <p>Legacy health checks hit GET /v1/ping every 10 seconds.</p>
      <h2>Timeouts and Limits</h2>
      <p>The default HTTP timeout is 30 seconds.</p>
      <p>Graceful shutdown drains in-flight requests for 15 seconds.</p>
      <p>Rate limits allow 100 requests per minute per workspace.</p>
    </main></body></html>
    """
    new_html = """
    <html><head><title>API Docs v2.0</title><meta name="version" content="2.0.0">
    <meta property="article:modified_time" content="2026-12-01T00:00:00Z"></head>
    <body><main>
      <h1>API Docs v2.0</h1>
      <h2>Requirements</h2>
      <p>Requires Python 3.12 or newer.</p>
      <h2>Endpoints</h2>
      <p>Added POST /v2/find with passage-level token budgeting.</p>
      <p>Deprecated POST /v1/query has been removed in v2.0 and returns HTTP 410 Gone.</p>
      <h2>Timeouts and Limits</h2>
      <p>The default HTTP timeout is 60 seconds.</p>
      <p>Graceful shutdown drains in-flight requests for 15 seconds.</p>
      <p>Rate limits allow 1200 requests per minute per workspace.</p>
    </main></body></html>
    """
    url_old = "https://example.com/v1.0/docs"
    url_new = "https://example.com/v2.0/docs"
    d_old = extract_document(url_old, old_html)
    d_new = extract_document(url_new, new_html)
    f_old = analyze_freshness(url=url_old, title=d_old.title, html=old_html, clean_text=d_old.full_text, reference_date="2026-12-26T00:00:00Z")
    f_new = analyze_freshness(url=url_new, title=d_new.title, html=new_html, clean_text=d_new.full_text, reference_date="2026-12-26T00:00:00Z")

    # Intentionally pass newer first to verify automatic older -> newer ordering
    drift = compare_documents(
        url_a=url_new,
        title_a=d_new.title,
        clean_text_a=d_new.full_text,
        sections_a=d_new.sections,
        freshness_a=f_new,
        url_b=url_old,
        title_b=d_old.title,
        clean_text_b=d_old.full_text,
        sections_b=d_old.sections,
        freshness_b=f_old,
    )
    assert drift.comparison_mode == "cross_url"
    assert drift.older_url == url_old
    assert drift.newer_url == url_new
    assert drift.older_version == "1.0.0"
    assert drift.newer_version == "2.0.0"
    assert drift.version_direction == "upgrade"
    assert drift.confidence > 0.7
    assert drift.limitations

    by_topic = {(c.kind, c.topic): c for c in drift.value_changes}
    assert by_topic[("runtime_version", "python")].old_value == "Python 3.9"
    assert by_topic[("runtime_version", "python")].new_value == "Python 3.12"
    assert by_topic[("runtime_version", "python")].breaking is True

    assert by_topic[("timeout", "http_timeout")].old_value == "30s"
    assert by_topic[("timeout", "http_timeout")].new_value == "60s"
    assert "30 seconds" in by_topic[("timeout", "http_timeout")].excerpt_old
    assert "60 seconds" in by_topic[("timeout", "http_timeout")].excerpt_new

    assert by_topic[("numeric", "rate_limit")].old_value == "100 req/min"
    assert by_topic[("numeric", "rate_limit")].new_value == "1200 req/min"

    # Unchanged shutdown drain (15s == 15s) must NOT appear as a change
    assert ("config_default", "shutdown_drain") not in by_topic
    # Endpoints: POST /v1/query removed, GET /v1/ping absent, POST /v2/find added
    ep_details = [c.detail for c in drift.value_changes if c.kind == "endpoint"]
    assert any("removed/deprecated: POST /v1/query" in d for d in ep_details)
    assert any("absent in newer version: GET /v1/ping" in d for d in ep_details)
    assert any("added: POST /v2/find" in d for d in ep_details)
    assert any(b.kind == "removed_endpoint" for b in drift.breaking_changes)
    assert any("deprecated" in d.lower() for d in drift.deprecations)


def test_cross_url_drift_does_not_pair_unrelated_same_unit_values():
    old_html = """
    <html><head><title>Svc v1.0</title><meta name="version" content="1.0.0"></head>
    <body><main><h1>Svc v1.0</h1>
      <h2>HTTP</h2><p>The default HTTP timeout is 30 seconds.</p>
      <h2>Tokens</h2><p>JWT assertions expire within 300 seconds.</p>
    </main></body></html>
    """
    new_html = """
    <html><head><title>Svc v2.0</title><meta name="version" content="2.0.0"></head>
    <body><main><h1>Svc v2.0</h1>
      <h2>Shutdown</h2><p>Graceful shutdown drains in-flight requests for 15 seconds.</p>
      <h2>Probes</h2><p>Health probes run every 10 seconds.</p>
    </main></body></html>
    """
    d_old = extract_document("https://example.com/v1", old_html)
    d_new = extract_document("https://example.com/v2", new_html)
    f_old = analyze_freshness(url="https://example.com/v1", title=d_old.title, html=old_html, clean_text=d_old.full_text)
    f_new = analyze_freshness(url="https://example.com/v2", title=d_new.title, html=new_html, clean_text=d_new.full_text)
    drift = compare_documents(
        url_a="https://example.com/v1",
        title_a=d_old.title,
        clean_text_a=d_old.full_text,
        sections_a=d_old.sections,
        freshness_a=f_old,
        url_b="https://example.com/v2",
        title_b=d_new.title,
        clean_text_b=d_new.full_text,
        sections_b=d_new.sections,
        freshness_b=f_new,
    )
    assert drift.value_changes == []


def test_real_world_bugs_major_url_version_and_section_normalization():
    # Bug 1: /docs/12/ and /docs/17/ single-integer major versions & permalink/number/case section diffs
    pg12 = """<html><head><title>PostgreSQL: Documentation: 12: 19.3. Connections</title></head>
    <body><main><h1>19.3. Connections</h1>
      <h2>19.3.1. Connection Settings</h2><p>max_connections old note.</p>
      <h2>19.3.2. Authentication</h2><p>Default password_encryption is md5.</p>
      <h2>19.3.3. SSL</h2><p>SSL config.</p>
    </main></body></html>"""
    pg17 = """<html><head><title>PostgreSQL: Documentation: 17: 19.3. Connections</title></head>
    <body><main><h1>19.3. Connections #</h1>
      <h2>19.3.1. Connection Settings #</h2><p>max_connections updated note.</p>
      <h2>19.3.2. TCP Settings #</h2><p>TCP tuning options.</p>
      <h2>19.3.3. Authentication #</h2><p>Default password_encryption is scram-sha-256.</p>
      <h2>19.3.4. SSL #</h2><p>SSL config updated.</p>
    </main></body></html>"""
    d12 = extract_document("https://www.postgresql.org/docs/12/runtime-config-connection.html", pg12)
    d17 = extract_document("https://www.postgresql.org/docs/17/runtime-config-connection.html", pg17)
    f12 = analyze_freshness(url=d12.url, title=d12.title, html=pg12, clean_text=d12.full_text)
    f17 = analyze_freshness(url=d17.url, title=d17.title, html=pg17, clean_text=d17.full_text)
    assert f12.primary_version == "12"
    assert f17.primary_version == "17"
    drift = compare_documents(
        url_a=d12.url, title_a=d12.title, clean_text_a=d12.full_text, sections_a=d12.sections, freshness_a=f12,
        url_b=d17.url, title_b=d17.title, clean_text_b=d17.full_text, sections_b=d17.sections, freshness_b=f17,
    )
    assert drift.version_direction == "upgrade"
    assert drift.added_sections == ["TCP Settings"]
    assert drift.removed_sections == []
    assert sorted(s for s in drift.modified_sections if s != "__root__") == ["Authentication", "Connection Settings", "SSL"]

    # Bug 2: Historical body prose ("Changed in version 3.4.3") must not override URL version /3.13/
    py313 = """<html><head><title>http.client — Python 3.13.18 documentation</title></head>
    <body><main><h1>http.client ¶</h1>
      <p>Changed in version 3.4.3: A.</p><p>Changed in version 3.4.3: B.</p>
      <p>Changed in version 3.4.3: C.</p><p>Changed in version 3.4.3: D.</p>
    </main></body></html>"""
    d_py = extract_document("https://docs.python.org/3.13/library/http.client.html", py313)
    f_py = analyze_freshness(url=d_py.url, title=d_py.title, html=py313, clean_text=d_py.full_text)
    assert f_py.primary_version is not None and f_py.primary_version.startswith("3.13")


def test_freshness_does_not_flag_current_release_history_or_encyclopedia_mentions():
    # 1. Current release-history page mentioning an older end-of-life release
    release_html = """
    <html>
      <head>
        <title>Django Release Status</title>
        <meta property="article:modified_time" content="2026-12-02T00:00:00Z">
      </head>
      <body><main>
        <h1>Django Release Status</h1>
        <p>Django 5.2 is the current LTS release and receives active security updates.</p>
        <p>Django 4.2 reached end-of-life in April 2026 and is no longer maintained. Earlier releases were superseded by 5.2.</p>
      </main></body>
    </html>
    """
    doc_rel = extract_document("https://example.com/releases/django", release_html)
    info_rel = analyze_freshness(
        url="https://example.com/releases/django",
        title=doc_rel.title,
        html=release_html,
        clean_text=doc_rel.full_text,
        reference_date="2026-12-26T00:00:00Z",
    )
    assert info_rel.is_likely_outdated is False
    assert info_rel.deprecation_signals == []
    assert info_rel.freshness_score >= 0.90

    # 2. Encyclopedia article mentioning a superseded historical source
    wiki_html = """
    <html>
      <head>
        <title>History of Harvard University</title>
        <meta property="article:modified_time" content="2026-12-10T00:00:00Z">
      </head>
      <body><main>
        <h1>History of Harvard University</h1>
        <p>Harvard University was founded in 1636 in Cambridge, Massachusetts.</p>
        <p>The 1650 charter was later amended, and several early bylaws were superseded by modern statutes.</p>
        <p>A 19th-century catalog edition is no longer updated and was replaced by digital archives.</p>
      </main></body>
    </html>
    """
    doc_wiki = extract_document("https://example.com/wiki/Harvard_History", wiki_html)
    info_wiki = analyze_freshness(
        url="https://example.com/wiki/Harvard_History",
        title=doc_wiki.title,
        html=wiki_html,
        clean_text=doc_wiki.full_text,
        reference_date="2026-12-26T00:00:00Z",
    )
    assert info_wiki.is_likely_outdated is False
    assert info_wiki.deprecation_signals == []
    assert info_wiki.freshness_score >= 0.90


def test_freshness_still_flags_genuinely_deprecated_and_discontinued_pages():
    # 1. Genuinely deprecated product page (explicit notice even with recent modified date)
    deprecated_html = """
    <html>
      <head>
        <title>FooSDK Reference</title>
        <meta property="article:modified_time" content="2026-12-20T00:00:00Z">
      </head>
      <body>
        <aside>Notice: This product is deprecated and superseded by FooSDK Next.</aside>
        <main><h1>FooSDK Reference</h1><p>API usage details.</p></main>
      </body>
    </html>
    """
    doc_dep = extract_document("https://example.com/foosdk", deprecated_html)
    info_dep = analyze_freshness(
        url="https://example.com/foosdk",
        title=doc_dep.title,
        html=deprecated_html,
        clean_text=doc_dep.full_text,
        reference_date="2026-12-26T00:00:00Z",
    )
    assert info_dep.is_likely_outdated is True
    assert "deprecated page" in info_dep.deprecation_signals
    assert info_dep.freshness_score <= 0.25

    # 2. Genuinely discontinued project page (self-referential statement in body without banner)
    discontinued_html = """
    <html>
      <head>
        <title>WidgetCLI</title>
        <meta property="article:modified_time" content="2026-12-15T00:00:00Z">
      </head>
      <body><main>
        <h1>WidgetCLI</h1>
        <p>This project has been discontinued and this project is no longer maintained.</p>
      </main></body>
    </html>
    """
    doc_disc = extract_document("https://example.com/widgetcli", discontinued_html)
    info_disc = analyze_freshness(
        url="https://example.com/widgetcli",
        title=doc_disc.title,
        html=discontinued_html,
        clean_text=doc_disc.full_text,
        reference_date="2026-12-26T00:00:00Z",
    )
    assert info_disc.is_likely_outdated is True
    assert any(s in info_disc.deprecation_signals for s in ("deprecated page", "no longer maintained"))
    assert info_disc.freshness_score <= 0.25
