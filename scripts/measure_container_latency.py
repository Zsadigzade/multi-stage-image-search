import json
import random
import statistics
import time
import urllib.request

HOST = "http://127.0.0.1:8001"
CONTAINER = "http://localhost:8000"
SEED = 20260826
N_WARMUP = 5
QUERIES = [
    "a red double decker bus",
    "a man riding a skateboard",
    "a plate of pizza on a table",
    "two cats sleeping",
    "a giraffe in a field",
    "people playing tennis",
    "a bowl of fruit",
    "snow covered mountain",
    "a train at a station",
    "a child holding an umbrella",
    "surfer on a wave",
    "a kitchen with wooden cabinets",
    "dog",
    "pizza",
    "a dog and a couch",
    "an airplane on a runway",
    "a clock tower",
    "a bathroom sink",
    "sheep grazing",
    "a laptop on a desk",
]


PACE = 2.2


def query(base, q):
    req = urllib.request.Request(
        f"{base}/api/retrieve/text",
        data=json.dumps({"query": q, "top_k": 10}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for _ in range(10):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            time.sleep(5)
    raise RuntimeError(f"{base} kept returning 429")


for base in (HOST, CONTAINER):
    for q in QUERIES[:N_WARMUP]:
        query(base, q)
        time.sleep(PACE)

rng = random.Random(SEED)
plan = [(q, rng.random() < 0.5) for q in QUERIES for _ in range(2)]
rng.shuffle(plan)

host, cont, diffs = [], [], []
for q, host_first in plan:
    if host_first:
        h = query(HOST, q)["total_ms"]
        c = query(CONTAINER, q)["total_ms"]
    else:
        c = query(CONTAINER, q)["total_ms"]
        h = query(HOST, q)["total_ms"]
    host.append(h)
    cont.append(c)
    diffs.append(c - h)
    time.sleep(PACE)


def pct(xs, p):
    s = sorted(xs)
    import math

    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def boot(xs, n=10000):
    r = random.Random(SEED)
    ms = sorted(statistics.mean(r.choices(xs, k=len(xs))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


print(f"paired samples: {len(plan)}  ({len(QUERIES)} queries x 2, order shuffled, seed {SEED})")
for name, xs in (("host    ", host), ("container", cont)):
    print(
        f"{name}  p50 {pct(xs, 50):6.1f} ms   p95 {pct(xs, 95):6.1f} ms   mean {statistics.mean(xs):6.1f} ms"
    )
lo, hi = boot(diffs)
print(
    f"paired delta (container - host): mean {statistics.mean(diffs):+.1f} ms, 95% CI [{lo:+.1f}, {hi:+.1f}]"
)
print("CI spans zero" if lo < 0 < hi else "CI clear of zero")
