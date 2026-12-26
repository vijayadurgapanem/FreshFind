"""SQLite WAL cache and snapshot history for FreshFind."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def hash_content(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:24]


@dataclass
class CachedPage:
    url: str
    status_code: int
    content_type: str
    etag: str | None
    last_modified: str | None
    title: str
    clean_text: str
    content_hash: str
    primary_version: str | None
    sections: dict[str, str]
    freshness: dict[str, Any]
    fetched_at: str
    expires_at: float
    passages: list[dict[str, Any]] | None = None
    outline: list[dict[str, Any]] | None = None
    hidden_injection_signals: list[str] = field(default_factory=list)
    visible_injection_signals: list[str] = field(default_factory=list)
    locked_signals: list[str] = field(default_factory=list)
    related_links: list[dict[str, Any]] = field(default_factory=list)
    quality_signals: list[str] = field(default_factory=list)


class FreshFindCache:
    """Thread-safe SQLite WAL cache with snapshot history for drift detection."""

    def __init__(self, db_path: str | Path = "freshfind_cache.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS pages (
                    url TEXT PRIMARY KEY,
                    status_code INTEGER NOT NULL,
                    content_type TEXT NOT NULL,
                    etag TEXT,
                    last_modified TEXT,
                    title TEXT NOT NULL,
                    clean_text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    primary_version TEXT,
                    sections_json TEXT NOT NULL,
                    freshness_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    passages_json TEXT,
                    outline_json TEXT,
                    injection_json TEXT
                )
                """
            )
            # Backward-compatible migration for existing databases created without structured columns
            existing_cols = {c[1] for c in cur.execute("PRAGMA table_info(pages)").fetchall()}
            for col_name in ("passages_json", "outline_json", "injection_json"):
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE pages ADD COLUMN {col_name} TEXT")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS page_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    title TEXT NOT NULL,
                    primary_version TEXT,
                    sections_json TEXT NOT NULL,
                    clean_text TEXT NOT NULL,
                    freshness_json TEXT NOT NULL,
                    etag TEXT,
                    last_modified TEXT,
                    fetched_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_snapshots_url_id ON page_snapshots(url, id DESC)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS search_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS url_aliases (
                    alias_url TEXT PRIMARY KEY,
                    target_url TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_url_aliases_target ON url_aliases(target_url)"
            )
            self._conn.commit()

    def _row_to_page(self, row: sqlite3.Row) -> CachedPage:
        keys = set(row.keys())
        passages_raw = row["passages_json"] if "passages_json" in keys else None
        outline_raw = row["outline_json"] if "outline_json" in keys else None
        inj_raw = row["injection_json"] if "injection_json" in keys else None
        inj = json.loads(inj_raw) if inj_raw else {}
        return CachedPage(
            url=row["url"],
            status_code=row["status_code"],
            content_type=row["content_type"],
            etag=row["etag"],
            last_modified=row["last_modified"],
            title=row["title"],
            clean_text=row["clean_text"],
            content_hash=row["content_hash"],
            primary_version=row["primary_version"],
            sections=json.loads(row["sections_json"]),
            freshness=json.loads(row["freshness_json"]),
            fetched_at=row["fetched_at"],
            expires_at=row["expires_at"],
            passages=json.loads(passages_raw) if passages_raw is not None else None,
            outline=json.loads(outline_raw) if outline_raw is not None else None,
            hidden_injection_signals=list(inj.get("hidden", [])) if isinstance(inj, dict) else [],
            visible_injection_signals=list(inj.get("visible", [])) if isinstance(inj, dict) else [],
            locked_signals=list(inj.get("locked", [])) if isinstance(inj, dict) else [],
            related_links=list(inj.get("related_links", [])) if isinstance(inj, dict) else [],
            quality_signals=list(inj.get("quality", [])) if isinstance(inj, dict) else [],
        )

    @staticmethod
    def _trailing_slash_variant(url: str) -> str | None:
        from urllib.parse import urlsplit, urlunsplit

        try:
            parts = urlsplit(url)
        except ValueError:
            return None
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            return None
        if parts.path in ("", "/"):
            return None
        alt_path = parts.path.rstrip("/") if parts.path.endswith("/") else parts.path + "/"
        return urlunsplit((parts.scheme, parts.netloc, alt_path, parts.query, parts.fragment))

    def get_page(self, url: str) -> CachedPage | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pages WHERE url = ?", (url,)).fetchone()
            if row is not None:
                return self._row_to_page(row)
            row = self._conn.execute(
                """
                SELECT p.* FROM url_aliases a
                JOIN pages p ON p.url = a.target_url
                WHERE a.alias_url = ?
                """,
                (url,),
            ).fetchone()
            if row is not None:
                return self._row_to_page(row)
            # Legacy fallback for existing rows saved before url_aliases (trailing-slash toggle only)
            alt_url = self._trailing_slash_variant(url)
            if alt_url:
                row = self._conn.execute("SELECT * FROM pages WHERE url = ?", (alt_url,)).fetchone()
                if row is not None:
                    return self._row_to_page(row)
            return None

    def get_latest_snapshot(self, url: str) -> CachedPage | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM page_snapshots WHERE url = ? ORDER BY id DESC LIMIT 1",
                (url,),
            ).fetchone()
            if not row:
                return None
            return CachedPage(
                url=row["url"],
                status_code=200,
                content_type="text/html",
                etag=row["etag"],
                last_modified=row["last_modified"],
                title=row["title"],
                clean_text=row["clean_text"],
                content_hash=row["content_hash"],
                primary_version=row["primary_version"],
                sections=json.loads(row["sections_json"]),
                freshness=json.loads(row["freshness_json"]),
                fetched_at=row["fetched_at"],
                expires_at=0.0,
            )

    def save_page(
        self,
        *,
        url: str,
        status_code: int,
        content_type: str,
        etag: str | None,
        last_modified: str | None,
        title: str,
        clean_text: str,
        primary_version: str | None,
        sections: dict[str, str],
        freshness: dict[str, Any],
        ttl_seconds: float = 300.0,
        fetched_at: str | None = None,
        record_snapshot: bool = True,
        passages: list[dict[str, Any]] | None = None,
        outline: list[dict[str, Any]] | None = None,
        hidden_injection_signals: list[str] | None = None,
        visible_injection_signals: list[str] | None = None,
        locked_signals: list[str] | None = None,
        related_links: list[dict[str, Any]] | None = None,
        quality_signals: list[str] | None = None,
        alias_url: str | None = None,
    ) -> CachedPage:
        ts = fetched_at or utc_now_iso()
        content_hash = hash_content(clean_text)
        expires_at = time.time() + ttl_seconds
        sections_json = json.dumps(sections, ensure_ascii=False)
        freshness_json = json.dumps(freshness, ensure_ascii=False)
        passages_json = json.dumps(passages, ensure_ascii=False) if passages is not None else None
        outline_json = json.dumps(outline, ensure_ascii=False) if outline is not None else None
        hidden_sig = list(hidden_injection_signals or [])
        visible_sig = list(visible_injection_signals or [])
        locked_sig = list(locked_signals or [])
        rel_links = list(related_links or [])
        qual_sig = list(quality_signals or [])
        injection_json = json.dumps(
            {
                "hidden": hidden_sig,
                "visible": visible_sig,
                "locked": locked_sig,
                "related_links": rel_links,
                "quality": qual_sig,
            },
            ensure_ascii=False,
        )

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pages (
                    url, status_code, content_type, etag, last_modified,
                    title, clean_text, content_hash, primary_version,
                    sections_json, freshness_json, fetched_at, expires_at,
                    passages_json, outline_json, injection_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    status_code=excluded.status_code,
                    content_type=excluded.content_type,
                    etag=excluded.etag,
                    last_modified=excluded.last_modified,
                    title=excluded.title,
                    clean_text=excluded.clean_text,
                    content_hash=excluded.content_hash,
                    primary_version=excluded.primary_version,
                    sections_json=excluded.sections_json,
                    freshness_json=excluded.freshness_json,
                    fetched_at=excluded.fetched_at,
                    expires_at=excluded.expires_at,
                    passages_json=excluded.passages_json,
                    outline_json=excluded.outline_json,
                    injection_json=excluded.injection_json
                """,
                (
                    url,
                    status_code,
                    content_type,
                    etag,
                    last_modified,
                    title,
                    clean_text,
                    content_hash,
                    primary_version,
                    sections_json,
                    freshness_json,
                    ts,
                    expires_at,
                    passages_json,
                    outline_json,
                    injection_json,
                ),
            )
            if alias_url and alias_url != url:
                self._conn.execute(
                    """
                    INSERT INTO url_aliases (alias_url, target_url)
                    VALUES (?, ?)
                    ON CONFLICT(alias_url) DO UPDATE SET target_url=excluded.target_url
                    """,
                    (alias_url, url),
                )
            if record_snapshot:
                latest = self._conn.execute(
                    "SELECT content_hash, primary_version FROM page_snapshots WHERE url = ? ORDER BY id DESC LIMIT 1",
                    (url,),
                ).fetchone()
                if (
                    latest is None
                    or latest["content_hash"] != content_hash
                    or latest["primary_version"] != primary_version
                ):
                    self._conn.execute(
                        """
                        INSERT INTO page_snapshots (
                            url, content_hash, title, primary_version,
                            sections_json, clean_text, freshness_json,
                            etag, last_modified, fetched_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            url,
                            content_hash,
                            title,
                            primary_version,
                            sections_json,
                            clean_text,
                            freshness_json,
                            etag,
                            last_modified,
                            ts,
                        ),
                    )
            self._conn.commit()

        return CachedPage(
            url=url,
            status_code=status_code,
            content_type=content_type,
            etag=etag,
            last_modified=last_modified,
            title=title,
            clean_text=clean_text,
            content_hash=content_hash,
            primary_version=primary_version,
            sections=sections,
            freshness=freshness,
            fetched_at=ts,
            expires_at=expires_at,
            passages=passages,
            outline=outline,
            hidden_injection_signals=hidden_sig,
            visible_injection_signals=visible_sig,
            locked_signals=locked_sig,
            related_links=rel_links,
            quality_signals=qual_sig,
        )

    def get_search(self, cache_key: str) -> tuple[str, list[dict[str, Any]]] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT provider, results_json, expires_at FROM search_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row or row["expires_at"] < time.time():
                return None
            return row["provider"], json.loads(row["results_json"])

    def set_search(
        self, cache_key: str, provider: str, results: list[dict[str, Any]], ttl_seconds: float = 180.0
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO search_cache (cache_key, provider, results_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    provider=excluded.provider,
                    results_json=excluded.results_json,
                    created_at=excluded.created_at,
                    expires_at=excluded.expires_at
                """,
                (cache_key, provider, json.dumps(results, ensure_ascii=False), now, now + ttl_seconds),
            )
            self._conn.commit()

    def stats(self) -> dict[str, int]:
        with self._lock:
            pages = self._conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
            snapshots = self._conn.execute("SELECT COUNT(*) FROM page_snapshots").fetchone()[0]
            return {"pages": int(pages), "snapshots": int(snapshots)}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
