# FreshFind

FreshFind is a lightweight Python, FastAPI, and SQLite (WAL) search and evidence retrieval engine built for AI agents. It focuses on returning compact, structured, source-grounded passages instead of raw whole-page HTML dumps, with built-in freshness scoring, drift detection, claim verification, prompt-injection defenses, and quality filtering.

FreshFind exposes both its **native API** and an **`agent-search/1` compatibility adapter** on the same endpoints (`/find`, `/inspect`, `/open`).

## Features

- **Live & offline search (`freshfind/search.py`)**
  - Pluggable search providers: `tavily_api` (optional, uses `Authorization: Bearer` header and basic search depth), `brave_api` (optional), `duckduckgo_html` (free fallback), and `local_corpus` (offline HTML fixture mode).
  - Total elapsed-time and fetch-deadline budgets (`16s` overall / `10s` fetch by default) with bounded concurrency, pooled HTTP connections, and Tavily snippet fallback when live fetches time out.
  - Domain include/exclude filtering and no silent corpus fallback in explicit `live` mode (or default `agent-search/1` mode unless `FRESHFIND_ALLOW_CORPUS_FALLBACK=1`).
- **Structured extraction (`freshfind/extract.py`)**
  - Strips boilerplate (`script`, `style`, `nav`, `footer`, `header`, `aside`, `form`, comments, hidden elements) while keeping a single BeautifulSoup parse per page across extraction and freshness analysis.
  - Preserves heading hierarchy, exact `char_start`/`char_end` passage offsets, document outlines, and syntax-highlighted `<pre>` code-block line breaks and indentation.
  - Extracts tables with captions, empty cells, `colspan`/`rowspan`, nested tables, and row-boundary splitting with repeated headers; extracts `<figure>`, `<figcaption>`, `<img alt>`, `<svg>` labels, and `<canvas>` fallback text.
  - Extracts up to 8 deduplicated related documentation links per page without automatically crawling them.
- **Ranking & quality filtering (`freshfind/extract.py`)**
  - Okapi BM25 ranking combined with phrase/bigram, heading coverage, version-match, freshness, role-aware, and documentation-authority boosts.
  - Canonical URL deduplication (ignoring fragments, tracking parameters, default ports, and trailing slashes while preserving original URLs), near-duplicate filtering, non-English mirror demotion when a canonical English page is present, and comparison-query diversity reserving evidence for both compared entities.
  - Bounded P1 quality multiplier (`[0.35, 1.0]`) that demotes parked domains, extremely thin pages (`< 20` words without structured content), excessive link/sponsored density, affiliate spam, keyword stuffing, and repetitive SEO titles without deleting results or penalizing search snippets, code blocks, tables, or concise documentation.
- **Freshness & drift detection (`freshfind/freshness.py`)**
  - Combines JSON-LD dates, `<meta>` timestamps, `<time>` elements, visible update labels, HTTP `Last-Modified`/`ETag`, semver extraction, and deprecation/EOL banners.
  - Compares consecutive SQLite snapshots to report content drift (`upgrade`/`downgrade`, changed sections, Jaccard similarity).
- **Claim verification (`freshfind/verify.py`)**
  - Decomposes claims into atomic facts (core terms, versions, years, numbers with units, negation polarity), anchors verbatim quotes to source spans, and flags contradictions and cross-source conflicts.
- **Security & access signals (`freshfind/fetcher.py`, `freshfind/extract.py`)**
  - Async `httpx` fetcher with SSRF protection (blocks private, loopback, and link-local addresses; unwraps NAT64 `64:ff9b::/96` and IPv4-mapped IPv6 addresses to validate embedded IPv4), byte caps, and conditional `ETag`/`Last-Modified` (`304 Not Modified`) handling.
  - Prompt-injection detection across visible text, hidden CSS patterns (opacity, tiny font, zero scale, matching fg/bg colors), invisible/bidi Unicode characters, `<title>`, `<meta>`, `title`/`alt` attributes, and `<svg>` text.
  - Locked-page detection for HTTP `401`/`402`/`403`/`451`, login redirects, and HTTP `200` paywall, login, or CAPTCHA gates.
- **SQLite WAL caching (`freshfind/cache.py`)**
  - Persists structured passages, outlines, freshness metadata, injection/locked/quality signals, and related links alongside snapshot history and search-cache entries.
  - Backward-compatible schema migration for databases created before structured columns were added.

## Architecture

```text
freshfind/
  main.py       FastAPI server, static UI hosting & agent-search/1 adapter (/ , /health, /find, /inspect, /open)
  static/       Zero-dependency HTML/CSS/vanilla-JS research workbench (index.html, styles.css, app.js)
  service.py    FreshFindEngine orchestration (budgets, caching, fetching, ranking)
  models.py     Pydantic v2 schemas for requests, responses, passages, and telemetry
  cache.py      Thread-safe SQLite WAL cache and snapshot history
  fetcher.py    Async httpx client with SSRF guard, pooling, and HTTP 304 support
  search.py     Search providers (Tavily, Brave, DuckDuckGo HTML, local_corpus)
  extract.py    HTML parsing, tables/charts/code blocks, ranking, quality filtering
  freshness.py  Multi-signal date/version/deprecation scoring and drift diffing
  verify.py     Atomic claim verification, verbatim quotes, and conflict detection
tests/          pytest unit and API integration tests
bench/
  corpus/       Synthetic offline HTML fixtures and manifest for local development
  run_bench.py  Offline development benchmark script
```

## Setup & Running Locally

Requires **Python 3.11+** (tested with Python 3.13).

### Windows (PowerShell)

```powershell
cd freshfind
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn freshfind.main:app --host 127.0.0.1 --port 8787
```

### Linux / macOS / Git Bash

```bash
cd freshfind
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m uvicorn freshfind.main:app --host 127.0.0.1 --port 8787
```

Open the **FreshFind Web UI** in your browser at:

- `http://127.0.0.1:8787/` (same-origin research workbench: search, source inspection, exact slice viewer, claim verification, page/drift viewer, and live backend health status)
- `http://127.0.0.1:8787/docs` (interactive OpenAPI documentation)

### Using the Frontend

1. Start the server with the command above and open `http://127.0.0.1:8787/`.
2. Check the **status pill** in the top-right header (`GET /health`) for version, cached page count, corpus availability, and configured providers.
3. Enter a query (or click one of the **offline corpus** sample chips to test without external API calls or Tavily credits), optionally adjust **Mode** (`Auto`, `Live Web`, `Local Corpus`), **Role**, **Freshness**, and **Results**, and click **Search** (`POST /find`).
4. On any result card:
   - Click **Inspect Outline** to load document sections, tables, charts, freshness signals, and openable slices (`POST /inspect`), then click any slice to view the exact content (`POST /open`).
   - Click **Verify Claim** to run native claim verification (`POST /inspect`) with verdicts, verbatim quotes, and conflict detection.
   - Click **Page & Drift** to open full passages and snapshot/cross-URL drift comparison (`POST /open`).
5. Keyboard shortcuts: `/` focuses search, `Esc` closes the status popover or mobile explorer drawer.

## Environment Variables

Copy `.env.example` as a reference and export only the variables you need in your shell (never commit real API keys):

| Variable | Default | Description |
| --- | --- | --- |
| `TAVILY_API_KEY` | unset | Optional Tavily API key for live search (sent via `Authorization: Bearer`) |
| `BRAVE_API_KEY` | unset | Optional Brave Search API key for live search |
| `FRESHFIND_DB_PATH` | `freshfind_cache.db` | Path to the SQLite WAL cache database |
| `FRESHFIND_CORPUS_DIR` | `bench/corpus` | Directory containing offline HTML fixtures for `corpus` mode |
| `FRESHFIND_ALLOW_PRIVATE` | `0` | Set to `1` to allow fetching loopback/private URLs (keep disabled in production) |
| `FRESHFIND_ALLOW_CORPUS_FALLBACK` | unset | Set to `1` to let `agent-search/1` requests without an explicit `mode` fall back to `local_corpus` |

## API Endpoints

FreshFind automatically dispatches between the native API and the `agent-search/1` compatibility adapter based on `contract: "agent-search/1"` or request shape:
- `/find`: compat when `contract == "agent-search/1"` or payload includes `role` or `freshness`.
- `/inspect`: compat when `contract == "agent-search/1"` or payload includes `url` without `claim`, `urls`, or `passages`.
- `/open`: compat when `contract == "agent-search/1"` or payload includes both `url` and `slice_id`.

### `GET /health`

Returns server status, version, cache counts, corpus availability, and configured search providers.

```bash
curl -s http://127.0.0.1:8787/health
```

### Native API

#### `POST /find`

```json
{
  "query": "Acme authentication OAuth2 PKCE rate limit",
  "mode": "corpus",
  "token_budget": 350,
  "prefer_fresh": true
}
```

#### `POST /inspect`

Verifies a factual claim against specific URLs, retrieved sources, or inline passages.

```json
{
  "claim": "The default HTTP timeout in PyRuntime v4.1 is 90 seconds.",
  "urls": ["https://docs.pyruntime.org/v4.1/config"],
  "mode": "corpus"
}
```

#### `POST /open`

Opens a single URL with optional query/section filtering and snapshot drift comparison.

```json
{
  "url": "https://docs.acme.dev/legacy/v1.4/auth",
  "section": "Authentication Flow",
  "max_tokens": 250,
  "check_drift": true,
  "mode": "corpus"
}
```

### `agent-search/1` Compatibility API

Response caps enforced by the compatibility adapter: `64 KB` for `/find` and `/inspect`, and `256 KB` for `/open` (trimming `related_links` if needed).

#### `POST /find` (`agent-search/1`)

```json
{
  "contract": "agent-search/1",
  "query": "Python asyncio TaskGroup cancellation",
  "role": "developer",
  "freshness": "latest",
  "max_results": 10,
  "mode": "live"
}
```

- `max_results` accepts integers clamped to `1..20` (default `10`).
- `freshness` honors booleans, strings (`latest`/`recent`/`any`/`historical`), or `{ "prefer_fresh": bool }`.

#### `POST /inspect` (`agent-search/1`)

Returns a section outline with `slice_id` handles, `freshness` metadata, `related_links`, and `warnings`.

```json
{
  "contract": "agent-search/1",
  "url": "https://docs.python.org/3.13/library/asyncio-task.html",
  "query": "TaskGroup",
  "mode": "live"
}
```

#### `POST /open` (`agent-search/1`)

Retrieves the exact passage content for a `slice_id` returned by `/inspect`.

```json
{
  "contract": "agent-search/1",
  "url": "https://docs.python.org/3.13/library/asyncio-task.html",
  "slice_id": "p_0e3dd0e3bf:13122:13919",
  "mode": "live"
}
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified test suite result: **90 passed** (covering extraction, tables/charts/code blocks, freshness and drift, claim verification, prompt-injection and locked-page detection, SSRF/NAT64 protection, Tavily/fallback handling, caching, ranking, quality filtering, budgets, `agent-search/1` compatibility, native API endpoints, and same-origin frontend integration).

## Known Limitations

- No headless browser/JavaScript rendering (intentionally omitted to stay lightweight).
- Claim verification uses deterministic lexical, numeric, unit, version, year, and negation heuristics rather than an NLI/LLM model.
- Free live search (`duckduckgo_html`) can be rate-limited or bot-challenged; configure `TAVILY_API_KEY` or `BRAVE_API_KEY` for reliable live search.
