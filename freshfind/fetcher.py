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

_BINARY_MEDIA_PREFIXES = ("image/", "audio/", "video/", "font/")
_BINARY_MEDIA_TYPES = frozenset(
    {
        "application/pdf",
        "application/octet-stream",
        "application/zip",
        "application/x-zip-compressed",
        "application/gzip",
        "application/x-gzip",
        "application/x-tar",
        "application/x-bzip2",
        "application/x-7z-compressed",
        "application/x-rar-compressed",
        "application/msword",
        "application/wasm",
    }
)
_BINARY_MAGIC_PREFIXES = (
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"PK\x03\x04",
    b"\x1f\x8b",
)


def _media_type(content_type: str) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def _is_unsupported_binary_content_type(content_type: str) -> bool:
    mt = _media_type(content_type)
    if not mt:
        return False
    if mt.startswith(_BINARY_MEDIA_PREFIXES) or mt in _BINARY_MEDIA_TYPES:
        return True
    if mt.startswith("application/vnd.") and not (mt.endswith("+json") or mt.endswith("+xml")):
        return True
    return False


def _looks_like_binary_bytes(sample: bytes) -> bool:
    if not sample:
        return False
    if sample.startswith(_BINARY_MAGIC_PREFIXES):
        return True
    head = sample[:1024]
    null_count = head.count(b"\x00")
    return null_count >= 2 or (len(head) >= 32 and (null_count / len(head)) > 0.02)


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
        self,
        client: httpx.AsyncClient,
        url: str,
        req_headers: dict[str, str],
        *,
        follow_redirects: bool = True,
    ) -> FetchResult:
        async with client.stream("GET", url, headers=req_headers, follow_redirects=follow_redirects) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            content_type = headers.get("content-type", "text/html")
            if resp.status_code == 304:
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status_code=304,
                    content_type=content_type,
                    body="",
                    headers=headers,
                    not_modified=True,
                )
            if resp.status_code < 400 and _is_unsupported_binary_content_type(content_type):
                mt = _media_type(content_type)
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    content_type=content_type,
                    body="",
                    headers=headers,
                    error=f"Unsupported binary content-type ({mt})",
                )
            chunks: list[bytes] = []
            total = 0
            sniffed = False
            async for chunk in resp.aiter_bytes():
                if not sniffed and chunk:
                    sniffed = True
                    if resp.status_code < 400 and _looks_like_binary_bytes(chunk):
                        label = "PDF" if chunk.startswith(b"%PDF-") else "binary"
                        return FetchResult(
                            url=url,
                            final_url=str(resp.url),
                            status_code=resp.status_code,
                            content_type=content_type,
                            body="",
                            headers=headers,
                            error=f"Unsupported {label} response content",
                        )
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
                content_type=content_type,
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
        extra_headers: dict[str, str] | None = None,
        follow_redirects: bool = True,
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
        if extra_headers:
            req_headers.update(extra_headers)

        try:
            if client is not None:
                return await self._stream_with_client(
                    client, url, req_headers, follow_redirects=follow_redirects
                )
            async with self.create_client() as owned_client:
                return await self._stream_with_client(
                    owned_client, url, req_headers, follow_redirects=follow_redirects
                )
        except Exception as exc:  # noqa: BLE001
            return FetchResult(
                url=url,
                final_url=url,
                status_code=0,
                content_type="",
                body="",
                error=f"{type(exc).__name__}: {exc}",
            )
