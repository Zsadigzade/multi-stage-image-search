import pytest
from app import ratelimit
from ratelimit import TokenBucketLimiter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_the_default_budgets_match_the_deployment_settings():
    from config import Settings

    defaults = Settings.model_fields
    assert ratelimit.DEFAULT_SEARCH_PER_MIN == defaults["RATE_LIMIT_SEARCH_PER_MIN"].default
    assert ratelimit.DEFAULT_HEAVY_PER_MIN == defaults["RATE_LIMIT_HEAVY_PER_MIN"].default
    assert ratelimit.DEFAULT_SEARCH_BURST == defaults["RATE_LIMIT_SEARCH_BURST"].default
    assert ratelimit.DEFAULT_HEAVY_BURST == defaults["RATE_LIMIT_HEAVY_BURST"].default


def test_a_fresh_policy_starts_on_the_default_budgets():
    policy = ratelimit._Policy()

    assert policy.search.capacity == ratelimit.DEFAULT_SEARCH_BURST
    assert policy.search.refill_per_sec == ratelimit.DEFAULT_SEARCH_PER_MIN / 60.0
    assert policy.heavy.capacity == ratelimit.DEFAULT_HEAVY_BURST
    assert policy.heavy.refill_per_sec == ratelimit.DEFAULT_HEAVY_PER_MIN / 60.0

    policy.configure(heavy_burst=3)
    assert policy.search.capacity == ratelimit.DEFAULT_SEARCH_BURST
    assert policy.heavy.capacity == 3


def test_allows_up_to_capacity_then_refuses():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=3, refill_per_sec=1.0, clock=clock)

    assert [limiter.allow("a") for _ in range(3)] == [True, True, True]
    assert limiter.allow("a") is False


def test_refills_over_time():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=2, refill_per_sec=1.0, clock=clock)

    assert limiter.allow("a") is True
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False

    clock.advance(1.0)
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False


def test_refill_never_exceeds_capacity():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=2, refill_per_sec=1.0, clock=clock)

    limiter.allow("a")
    limiter.allow("a")
    clock.advance(10_000.0)

    assert [limiter.allow("a") for _ in range(2)] == [True, True]
    assert limiter.allow("a") is False


def test_buckets_are_per_key():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=1, refill_per_sec=1.0, clock=clock)

    assert limiter.allow("a") is True
    assert limiter.allow("a") is False
    assert limiter.allow("b") is True


def test_retry_after_reports_seconds_until_next_token():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=1, refill_per_sec=0.5, clock=clock)

    limiter.allow("a")
    assert limiter.allow("a") is False
    assert limiter.retry_after("a") == pytest.approx(2.0, abs=0.01)


def test_retry_after_is_zero_for_an_unseen_key():
    limiter = TokenBucketLimiter(capacity=1, refill_per_sec=1.0, clock=FakeClock())
    assert limiter.retry_after("never-seen") == 0.0


def test_bucket_table_is_bounded():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=1, refill_per_sec=1.0, clock=clock, max_keys=10)

    for i in range(100):
        limiter.allow(f"client-{i}")

    assert len(limiter._buckets) <= 10


class FakeRequest:
    def __init__(self, headers=None, client_host="1.2.3.4"):
        self.headers = headers or {}
        self.client = type("C", (), {"host": client_host})() if client_host else None


def test_client_key_uses_socket_peer_when_forwarded_not_trusted():
    req = FakeRequest({"x-forwarded-for": "9.9.9.9"})
    assert ratelimit.client_key(req, trust_forwarded_for=False) == "1.2.3.4"


def test_client_key_uses_forwarded_for_when_trusted():
    req = FakeRequest({"x-forwarded-for": "9.9.9.9"})
    assert ratelimit.client_key(req, trust_forwarded_for=True) == "9.9.9.9"


def test_client_key_reads_forwarded_for_from_the_right():
    req = FakeRequest({"x-forwarded-for": "9.9.9.9, 203.0.113.7"})
    assert ratelimit.client_key(req, trust_forwarded_for=True, trusted_hops=1) == "203.0.113.7"


def test_client_key_honours_a_deeper_proxy_chain():
    req = FakeRequest({"x-forwarded-for": "1.1.1.1, 203.0.113.7, 10.0.0.5"})
    assert ratelimit.client_key(req, trust_forwarded_for=True, trusted_hops=2) == "203.0.113.7"


def test_spoofed_forwarded_for_cannot_mint_a_fresh_bucket():
    keys = {
        ratelimit.client_key(
            FakeRequest({"x-forwarded-for": f"10.0.0.{i}, 203.0.113.7"}),
            trust_forwarded_for=True,
            trusted_hops=1,
        )
        for i in range(50)
    }
    assert keys == {"203.0.113.7"}


def test_client_key_tolerates_a_shorter_chain_than_configured():
    req = FakeRequest({"x-forwarded-for": "203.0.113.7"})
    assert ratelimit.client_key(req, trust_forwarded_for=True, trusted_hops=3) == "203.0.113.7"


def test_spoofing_is_blocked_end_to_end(client):
    ratelimit.configure(
        search_per_min=600,
        heavy_per_min=60,
        heavy_burst=2,
        trust_forwarded_for=True,
        trusted_hops=1,
    )

    codes = [
        client.get(
            "/api/images/dummy/heatmap",
            params={"query": "q"},
            headers={"X-Forwarded-For": f"10.9.9.{i}, 203.0.113.7"},
        ).status_code
        for i in range(6)
    ]

    assert codes.count(200) == 2, "a rotating X-Forwarded-For minted new buckets"
    assert codes[-1] == 429


def test_client_key_falls_back_when_forwarded_header_absent():
    req = FakeRequest()
    assert ratelimit.client_key(req, trust_forwarded_for=True) == "1.2.3.4"


def test_client_key_handles_missing_peer():
    req = FakeRequest(client_host=None)
    assert ratelimit.client_key(req, trust_forwarded_for=False) == "unknown"


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/api/images/abc/heatmap", "heavy"),
        ("/api/retrieve/image", "heavy"),
        ("/api/retrieve/image_url", "heavy"),
        ("/api/retrieve/text", "search"),
        ("/api/stats", "search"),
        ("/api/metrics", "search"),
        ("/api/health", None),
        ("/media/thumbnails/x.jpg", None),
        ("/", None),
        ("/assets/index.js", None),
    ],
)
def test_path_classification(path, expected):
    assert ratelimit.classify_path(path) == expected


def test_heavy_endpoint_returns_429_after_burst(client):
    ratelimit.configure(search_per_min=600, heavy_per_min=60, heavy_burst=2)

    codes = [
        client.get("/api/images/dummy/heatmap", params={"query": "a dog"}).status_code
        for _ in range(5)
    ]

    assert codes.count(200) == 2
    assert codes[-1] == 429


def test_429_carries_retry_after(client):
    ratelimit.configure(search_per_min=600, heavy_per_min=60, heavy_burst=1)

    client.get("/api/images/dummy/heatmap", params={"query": "q"})
    blocked = client.get("/api/images/dummy/heatmap", params={"query": "q"})

    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1


def test_text_search_has_its_own_budget(client):
    ratelimit.configure(search_per_min=600, heavy_per_min=60, heavy_burst=1)

    client.get("/api/images/dummy/heatmap", params={"query": "q"})
    assert client.get("/api/images/dummy/heatmap", params={"query": "q"}).status_code == 429

    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": 10})
    assert resp.status_code == 200


def test_health_is_never_rate_limited(client):
    ratelimit.configure(search_per_min=600, heavy_per_min=60, heavy_burst=1)

    client.get("/api/images/dummy/heatmap", params={"query": "q"})
    client.get("/api/images/dummy/heatmap", params={"query": "q"})

    for _ in range(20):
        assert client.get("/api/health").status_code == 200


def test_disabled_limiter_lets_everything_through(client):
    ratelimit.configure(search_per_min=600, heavy_per_min=60, heavy_burst=1, enabled=False)

    for _ in range(5):
        resp = client.get("/api/images/dummy/heatmap", params={"query": "q"})
        assert resp.status_code == 200
