"""Async HTTP fetcher with pooling, SSRF protection, byte caps, and conditional GETs."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx

DEFAULT_USER_AGENT = "FreshFind/0.1 (HackTheFlame2.0; +https://github.com/freshfind)"
MAX_BYTES = 2 * 1024 * 1024  # 2 MB cap keeps RAM footprint small on 6 GB machines
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


@dataclass
class FetchResult:
    url: str
    final_url: str
    status_code: int
    content_type: str
    body: str
    headers: dict[str, str] = field(default_factory=dict)
    not_modified: bool = False
    error: str | None = None


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_blocked_ip(str(ip.ipv4_mapped))
        if ip in _NAT64_WELL_KNOWN_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            return _is_blocked_ip(str(embedded_v4))
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_url(url: str, *, allow_private: bool = False) -> tuple[bool, str | None]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"Unsupported URL scheme: {parsed.scheme}"
    host = parsed.hostname
    if not host:
        return False, "Missing hostname"
    if not allow_private:
        if host.lower() in ("localhost", "metadata.google.internal"):
            return False, "Blocked local/metadata host"
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                if _is_blocked_ip(info[4][0]):
                    return False, f"Blocked private/reserved IP for host: {host}"
        except socket.gaierror:
            return False, f"DNS resolution failed for host: {host}"
    return True, None


class PageFetcher:
    def __init__(
        self,
        *,
        timeout: float = 10.0,
        max_bytes: int = MAX_BYTES,
        allow_private: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.allow_private = allow_private
        self._transport = transport

    def create_client(self) -> httpx.AsyncClient:
        """Create a reusable pooled AsyncClient for batch fetches."""
        return httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=True,
            max_redirects=5,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            transport=self._transport,
        )

    async def _stream_with_client(
        self, client: httpx.AsyncClient, url: str, req_headers: dict[str, str]
    ) -> FetchResult:
        async with client.stream("GET", url, headers=req_headers) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            if resp.status_code == 304:
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status_code=304,
                    content_type=headers.get("content-type", "text/html"),
                    body="",
                    headers=headers,
                    not_modified=True,
                )
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > self.max_bytes:
                    remaining = self.max_bytes - (total - len(chunk))
                    if remaining > 0:
                        chunks.append(chunk[:remaining])
                    break
                chunks.append(chunk)
            raw = b"".join(chunks)
            encoding = resp.encoding or "utf-8"
            text = raw.decode(encoding, errors="replace")
            return FetchResult(
                url=url,
                final_url=str(resp.url),
                status_code=resp.status_code,
                content_type=headers.get("content-type", "text/html"),
                body=text,
                headers=headers,
            )

    async def fetch(
        self,
        url: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> FetchResult:
        ok, err = await asyncio.to_thread(validate_url, url, allow_private=self.allow_private)
        if not ok:
            return FetchResult(
                url=url, final_url=url, status_code=0, content_type="", body="", error=err
            )

        req_headers = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain,text/markdown;q=0.9,*/*;q=0.5",
        }
        if etag:
            req_headers["If-None-Match"] = etag
        if last_modified:
            req_headers["If-Modified-Since"] = last_modified

        try:
            if client is not None:
                return await self._stream_with_client(client, url, req_headers)
            async with self.create_client() as owned_client:
                return await self._stream_with_client(owned_client, url, req_headers)
        except Exception as exc:  # noqa: BLE001
            return FetchResult(
                url=url,
                final_url=url,
                status_code=0,
                content_type="",
                body="",
                error=f"{type(exc).__name__}: {exc}",
            )
