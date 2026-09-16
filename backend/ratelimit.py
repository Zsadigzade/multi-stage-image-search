from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

_UNLIMITED_PREFIXES = ("/media/", "/assets/")
_UNLIMITED_EXACT = ("/api/health",)

_HEAVY_PREFIXES = ("/api/retrieve/image",)
_HEAVY_SUFFIXES = ("/heatmap",)

DEFAULT_SEARCH_PER_MIN = 60
DEFAULT_HEAVY_PER_MIN = 30
DEFAULT_SEARCH_BURST = 20
DEFAULT_HEAVY_BURST = 10


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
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
                bucket.tokens = min(self.capacity, bucket.tokens + elapsed * self.refill_per_sec)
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


def classify_path(path: str) -> str | None:
    if path in _UNLIMITED_EXACT:
        return None
    if path.startswith(_UNLIMITED_PREFIXES):
        return None
    if not path.startswith("/api/"):
        return None
    if path.startswith(_HEAVY_PREFIXES) or path.endswith(_HEAVY_SUFFIXES):
        return "heavy"
    return "search"


def client_key(request, trust_forwarded_for: bool, trusted_hops: int = 1) -> str:
    if trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if parts:
                hops = max(1, trusted_hops)
                return parts[-hops] if len(parts) >= hops else parts[0]
    client = request.client
    return client.host if client else "unknown"


class _Policy:
    def __init__(self):
        self.enabled = True
        self.trust_forwarded_for = False
        self.trusted_hops = 1
        self._search_per_min = DEFAULT_SEARCH_PER_MIN
        self._heavy_per_min = DEFAULT_HEAVY_PER_MIN
        self._search_burst = DEFAULT_SEARCH_BURST
        self._heavy_burst = DEFAULT_HEAVY_BURST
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
            search_per_min = self._search_per_min
        if heavy_per_min is None:
            heavy_per_min = self._heavy_per_min
        if search_burst is None:
            search_burst = self._search_burst
        if heavy_burst is None:
            heavy_burst = self._heavy_burst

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
    policy.configure(**kwargs)


def reset() -> None:
    policy.enabled = True
    policy.trust_forwarded_for = False
    policy.trusted_hops = 1
    policy.configure(
        search_per_min=DEFAULT_SEARCH_PER_MIN,
        heavy_per_min=DEFAULT_HEAVY_PER_MIN,
        search_burst=DEFAULT_SEARCH_BURST,
        heavy_burst=DEFAULT_HEAVY_BURST,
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
