"""Rate limiting per IP address, for when the app is public.

Two endpoints cost real CPU: making a heatmap (about 335 ms if it is not cached)
and fetching an image URL. The free hosting gives two shared cores, so one client
looping on either of those slows down everyone. They get a smaller budget than
normal text search.

The counters are kept in memory in this process. That is fine because we deploy
one container with one worker. Running more than one worker would need a shared
store like Redis, and this file is what would have to change.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

# Never limited. The health check must still answer while a client is blocked,
# and static files are cheap to serve.
_UNLIMITED_PREFIXES = ("/media/", "/assets/")
_UNLIMITED_EXACT = ("/api/health",)

# The expensive ones: they run the model or fetch a URL.
_HEAVY_PREFIXES = ("/api/search/image",)
_HEAVY_SUFFIXES = ("/heatmap",)

# The starting budgets, in one place. They were written out three times -- here,
# in _Policy.__init__ and in reset() -- which is three chances for a change to
# land in two of them. backend/config.py carries the same four numbers as the
# deployment defaults, and test_ratelimit.py asserts the two agree.
DEFAULT_SEARCH_PER_MIN = 60
DEFAULT_HEAVY_PER_MIN = 30
DEFAULT_SEARCH_BURST = 20
DEFAULT_HEAVY_BURST = 10


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    """Token bucket algorithm, one bucket per client.

    Each client has a bucket of tokens. A request costs one token. Tokens come
    back at refill_per_sec, up to capacity. So capacity is how many requests can
    be made at once and refill_per_sec is the long term rate.

    The buckets are kept in an OrderedDict used as an LRU with at most max_keys
    entries. The key is the client IP, which the caller controls, so an unlimited
    dict here would let someone fill our memory.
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
        """How many seconds until this client has one full token again."""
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
# Which limit applies to which request
# ---------------------------------------------------------------------------


def classify_path(path: str) -> str | None:
    """Return "heavy", "search", or None when the path is not limited."""
    if path in _UNLIMITED_EXACT:
        return None
    if path.startswith(_UNLIMITED_PREFIXES):
        return None
    if not path.startswith("/api/"):
        # The React app and its files.
        return None
    if path.startswith(_HEAVY_PREFIXES) or path.endswith(_HEAVY_SUFFIXES):
        return "heavy"
    return "search"


def client_key(request, trust_forwarded_for: bool, trusted_hops: int = 1) -> str:
    """Work out which client a request came from.

    Behind a proxy every request looks like it comes from the proxy, so the only
    way to tell clients apart is the X-Forwarded-For header. But with no proxy in
    front that header is just something the caller typed, which is why it is only
    used when TRUST_FORWARDED_FOR is on.

    Read the header from the right, not the left. Each proxy appends, so it looks
    like "faked, real client, proxy1, proxy2". The first entry is whatever the
    caller wrote. Using it would give every request a brand new bucket and the
    limiter would stop working. trusted_hops has to match how many proxies are
    actually in front of us.
    """
    if trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if parts:
                hops = max(1, trusted_hops)
                # If there are fewer entries than configured hops, take the first
                # one, since that is the best we have.
                return parts[-hops] if len(parts) >= hops else parts[0]
    # Starlette always sets request.client, but it is None when there is no
    # socket peer -- an ASGI transport that does not carry one, or a test client.
    client = request.client
    return client.host if client else "unknown"


# ---------------------------------------------------------------------------
# Current settings
# ---------------------------------------------------------------------------


class _Policy:
    """The limiter settings in use. One object for the whole process."""

    def __init__(self):
        self.enabled = True
        self.trust_forwarded_for = False
        self.trusted_hops = 1
        # configure() keeps whichever budget the caller does not override, so
        # these have to exist before the first call rather than being conjured
        # by a getattr default inside it -- a default standing in for state
        # __init__ should have set turns a missing attribute into a plausible
        # wrong answer instead of a crash.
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
    """Change the settings. This also empties every bucket."""
    policy.configure(**kwargs)


def reset() -> None:
    """Put the defaults back and empty every bucket. Used by the tests."""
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
