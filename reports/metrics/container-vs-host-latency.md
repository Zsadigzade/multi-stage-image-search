# Container vs host latency — interleaved, and no detectable difference

**Outcome: the container is not measurably slower than the host process.** Over 40
paired samples the difference is **−2.8 ms** with a 95 % confidence interval of
**[−14.2, +8.6] ms** — an interval that spans zero, so this run does not detect a
containerisation cost either way.

Run 2026-08-26. Regenerable: `scripts/measure_container_latency.py`, seed
`20260826`.

## Why this measurement exists

The README quoted 39.6 ms in a host process against ~77 ms in the container, and
the supervisor report could not use either figure. Both were taken
condition-by-condition on different occasions, and this project has already been
caught by exactly that: an earlier benchmark produced a tidy "+18.7 ms" effect
that was entirely machine drift and collapsed to +0.5 ms once interleaved and
shuffled.

The 2026-08-25 deployment capture then measured 101–843 ms, but ran while two
other work streams saturated the same four cores, so it establishes a bound
rather than a figure.

Neither is a comparison. This is.

## Method

Both targets serve the same index — the container's `chroma.sqlite3` was verified
`md5 d6c8301d538fc34741aadc887ada6244`, identical to the host's file, so the two
processes are reading byte-identical data.

- 20 queries × 2 repetitions = **40 paired samples**.
- Every query is sent to **both** targets back to back. Which target goes first is
  drawn per sample and the whole plan is shuffled, seed `20260826`, so ordering
  cannot align with a condition.
- 5 warm-up queries per target, discarded.
- The figure read is the **server's own `total_ms`**, not client wall-clock, so
  loopback HTTP overhead is excluded from both sides equally.
- Comparison is a **bootstrap CI over the per-query differences** (10 000
  resamples), not two means. The unpaired spread here is wider than the effect
  being looked for, which is precisely the condition under which mean-versus-mean
  invents results.

The server rate-limits to 30/min per IP with a burst of 10. That limiter is part
of the artifact under test, so the harness paces itself under the limit and waits
out any 429 rather than switching it off. Sleeping between requests cannot bias
the result, because the quantity read is measured inside the server.

## Result

| target | p50 | p95 | mean |
|---|---|---|---|
| host process (`:8001`) | 78.5 ms | 117.6 ms | 83.1 ms |
| container (`:8000`) | 71.1 ms | 128.7 ms | 80.3 ms |

Paired delta, container − host: **−2.8 ms, 95 % CI [−14.2, +8.6]**. The interval
spans zero.

Percentiles are nearest-rank, matching `/api/metrics`, so every figure quoted is
a latency that was actually observed rather than an interpolation between two.

## Conditions

Quote these with the numbers. The machine was **not idle**: Docker Desktop and a
Vite dev server were running throughout, and this is a four-core laptop. That is
why the absolute figures sit above the README's 39.6 ms host reading.

It is also why the run is paired. Load that inflates one arm inflates the other
within the same second, which is the whole reason the comparison survives
conditions the absolute numbers do not. **The delta is the result here; the p50s
are context.**

## What this does and does not say

**Says:** running the FastAPI app inside the deployment image costs no detectable
latency against running it directly on the host, on this index, on this machine.
The containerisation is not where a latency budget goes.

**Does not say:** what the Space will do. Different CPU, different memory
pressure, a shared tenant and a cold start are all unmeasured here. A free-tier
box is not this laptop, and nothing in this file forecasts one.

**Does not say:** that 71 ms is the deployment's latency. It is this machine's
figure under this load. Quote the conditions or do not quote the number.
