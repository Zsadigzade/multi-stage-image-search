"""
Per-IP rate limiting for the public deployment.

A public URL exposes two endpoints that cost real CPU: heatmap generation
(~335 ms per uncached call) and the server-side URL fetcher. On the two vCPUs a
free container gets, a single client looping over either one starves everyone
else, so both get a much smaller budget than plain text search.

Deliberately in-process and in-memory. The deployment is a single container with
a single worker, so a shared store would add a dependency and buy nothing. If
this ever runs multiple workers, this file is the thing that has to change.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

# Paths that are never limited: liveness has to answer even while a client is
# being throttled, and static assets are served by the OS page cache anyway.
_UNLIMITED_PREFIXES = ("/media/", "/assets/")
_UNLIMITED_EXACT = ("/api/health",)

# Expensive: model inference or an outbound fetch per request.
_HEAVY_PREFIXES = ("/api/search/image",)
_HEAVY_SUFFIXES = ("/heatmap",)


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    """
    Classic token bucket, one bucket per key.

    `capacity` is the burst a fresh client may spend at once; `refill_per_sec`
    is the sustained rate it recovers at. The bucket table is an LRU capped at
    `max_keys` — keying an unbounded dict on a client-controlled value is a
    memory-exhaustion primitive.
    """

    def __init__(
        self,
        capacity: float,
        refill_per_sec: float,
        clock=time.monotonic,
        max_keys: int = 10_000,
    ):
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self._clock = clock
        self._max_keys = max_keys
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()
        self._lock = threading.Lock()

    def _touch(self, key: str) -> _Bucket:
        now = self._clock()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=self.capacity, updated=now)
            self._buckets[key] = bucket
            while len(self._buckets) > self._max_keys:
                self._buckets.popitem(last=False)
        else:
            elapsed = now - bucket.updated
            if elapsed > 0:
                bucket.tokens = min(
                    self.capacity, bucket.tokens + elapsed * self.refill_per_sec
                )
                bucket.updated = now
            self._buckets.move_to_end(key)
        return bucket

    def allow(self, key: str) -> bool:
        with self._lock:
            bucket = self._touch(key)
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return True
            return False

    def retry_after(self, key: str) -> float:
        """Seconds until this key has a whole token again."""
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                return 0.0
            missing = 1.0 - bucket.tokens
            if missing <= 0 or self.refill_per_sec <= 0:
                return 0.0
            return missing / self.refill_per_sec

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


# ---------------------------------------------------------------------------
# Request classification
# ---------------------------------------------------------------------------


def classify_path(path: str) -> str | None:
    """Return the limiter class for a path, or None if it is not limited."""
    if path in _UNLIMITED_EXACT:
        return None
    if path.startswith(_UNLIMITED_PREFIXES):
        return None
    if not path.startswith("/api/"):
        # The SPA and its assets.
        return None
    if path.startswith(_HEAVY_PREFIXES) or path.endswith(_HEAVY_SUFFIXES):
        return "heavy"
    return "search"


def client_key(request, trust_forwarded_for: bool, trusted_hops: int = 1) -> str:
    """
    Identify the caller.

    Behind a reverse proxy every request arrives from the same socket peer, so
    the forwarded header is the only thing that distinguishes clients — but that
    header is caller-controlled and trivially spoofed when there is no proxy in
    front. Hence the explicit flag rather than "use it if present".

    Read from the *right*, not the left. Proxies append, so the header arrives as
    `spoofed…, real-client, proxy1, …, proxyN-1` — the leftmost entry is whatever
    the caller invented, and using it hands out a fresh bucket per request, which
    defeats the limiter completely and evicts honest clients from the LRU while
    doing it. Entry `-trusted_hops` is the address the innermost trusted proxy
    actually observed, so `trusted_hops` must equal the number of proxies in
    front of this process.
    """
    if trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if parts:
                hops = max(1, trusted_hops)
                # Fewer entries than expected hops means the chain is shorter
                # than configured; the leftmost is then the best available and
                # no more spoofable than the peer already is.
                return parts[-hops] if len(parts) >= hops else parts[0]
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client else None
    return host or "unknown"


# ---------------------------------------------------------------------------
# Module-level policy
# ---------------------------------------------------------------------------


class _Policy:
    """Live limiter configuration. One instance, rebuilt by `configure()`."""

    def __init__(self):
        self.enabled = True
        self.trust_forwarded_for = False
        self.trusted_hops = 1
        self.search: TokenBucketLimiter | None = None
        self.heavy: TokenBucketLimiter | None = None
        self.configure()

    def configure(
        self,
        search_per_min: int | None = None,
        heavy_per_min: int | None = None,
        search_burst: int | None = None,
        heavy_burst: int | None = None,
        enabled: bool | None = None,
        trust_forwarded_for: bool | None = None,
        trusted_hops: int | None = None,
    ) -> None:
        if search_per_min is None:
            search_per_min = getattr(self, "_search_per_min", 60)
        if heavy_per_min is None:
            heavy_per_min = getattr(self, "_heavy_per_min", 30)
        if search_burst is None:
            search_burst = getattr(self, "_search_burst", 20)
        if heavy_burst is None:
            heavy_burst = getattr(self, "_heavy_burst", 10)

        self._search_per_min = search_per_min
        self._heavy_per_min = heavy_per_min
        self._search_burst = search_burst
        self._heavy_burst = heavy_burst

        if enabled is not None:
            self.enabled = enabled
        if trust_forwarded_for is not None:
            self.trust_forwarded_for = trust_forwarded_for
        if trusted_hops is not None:
            self.trusted_hops = trusted_hops

        self.search = TokenBucketLimiter(search_burst, search_per_min / 60.0)
        self.heavy = TokenBucketLimiter(heavy_burst, heavy_per_min / 60.0)

    def limiter_for(self, kind: str) -> TokenBucketLimiter:
        return self.heavy if kind == "heavy" else self.search


policy = _Policy()


def configure(**kwargs) -> None:
    """Reconfigure the live policy. Resets all buckets."""
    policy.configure(**kwargs)


def reset() -> None:
    """Restore shipped defaults and drop every bucket. Used by tests."""
    policy.enabled = True
    policy.trust_forwarded_for = False
    policy.trusted_hops = 1
    policy.configure(
        search_per_min=60, heavy_per_min=30, search_burst=20, heavy_burst=10
    )


def configure_from_settings(settings) -> None:
    policy.configure(
        search_per_min=settings.RATE_LIMIT_SEARCH_PER_MIN,
        heavy_per_min=settings.RATE_LIMIT_HEAVY_PER_MIN,
        search_burst=settings.RATE_LIMIT_SEARCH_BURST,
        heavy_burst=settings.RATE_LIMIT_HEAVY_BURST,
        enabled=settings.RATE_LIMIT_ENABLED,
        trust_forwarded_for=settings.TRUST_FORWARDED_FOR,
        trusted_hops=settings.TRUSTED_PROXY_HOPS,
    )


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if not policy.enabled:
            return await call_next(request)

        kind = classify_path(request.url.path)
        if kind is None:
            return await call_next(request)

        key = client_key(request, policy.trust_forwarded_for, policy.trusted_hops)
        limiter = policy.limiter_for(kind)

        if not limiter.allow(key):
            retry_after = max(1, int(limiter.retry_after(key) + 0.999))
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        "Rate limit exceeded. This is a public demo running on "
                        "two shared CPU cores; please slow down."
                    )
                },
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)
