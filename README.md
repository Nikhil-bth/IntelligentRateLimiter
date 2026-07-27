# Intelligent Rate Limiter Proxy

A proxy in front of an LLM provider that adds token-aware rate limiting,
semantic request deduplication, and graceful degradation during upstream
outages — built with a hand-rolled token estimator and hand-rolled TF-IDF
similarity (no tokenizer or ML libraries).

See **`design_doc.md`** for the full write-up: token estimation
methodology and error analysis, similarity threshold behavior with real
measured examples, the degraded-mode cache-reuse policy, a walkthrough of
the 500-request/10-minute-outage scenario, and the rate limiter's
concurrency guarantees (and their limits).

## Project layout

```
rate-limiter-proxy/
  mock_llm/main.py      # fake LLM provider, deterministic failure modes
  proxy/
    config.py           # every threshold, env-var overridable
    token_estimator.py  # hand-rolled token heuristic
    similarity.py       # hand-rolled TF-IDF + cosine similarity
    cache.py            # per-API-key semantic cache with TTL
    rate_limiter.py      # rolling-window token budget, reserve/finalize
    llm_client.py        # retries + circuit breaker for degraded mode
    metrics.py
    main.py              # the proxy FastAPI app (/v1/chat, /v1/metrics)
  tests/test_scenarios.py
  design_doc.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Running the two services

**One command (recommended):**

```bash
./run.sh
```

Starts both services, waits for each to become ready, and streams their
logs. Ctrl-C stops both cleanly. Override ports with
`MOCK_PORT=... PROXY_PORT=... ./run.sh`.

**Or manually, in two terminals:**

```bash
python -m uvicorn mock_llm.main:app --port 8001
```

```bash
python -m uvicorn proxy.main:app --port 8000
```

## Trying it out

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"api_key": "key_123", "prompt": "What is the capital of Japan?"}'

# Send the same prompt again -> should come back with "cached": true
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"api_key": "key_123", "prompt": "What is the capital of Japan?"}'

curl http://127.0.0.1:8000/v1/metrics
```

### Simulating an outage

The mock LLM's mode can be changed at runtime without restarting it:

```bash
curl -X POST http://127.0.0.1:8001/admin/mode -d '{"mode": "down"}' \
  -H "Content-Type: application/json"

# ... requests to the proxy now serve degraded/cached responses or 503 ...

curl -X POST http://127.0.0.1:8001/admin/mode -d '{"mode": "normal"}' \
  -H "Content-Type: application/json"
```

Available modes: `normal`, `slow` (2s latency), `flaky` (fails every other
request), `always_429`, `always_500`, `down` (immediate 503), `random`
(latency 200-800ms, ~10% random failure).

## Running the tests

The test suite starts both services itself (as real HTTP servers in
background threads), so no manual setup is needed:

```bash
pytest tests/ -v
```

This covers all six required scenarios:
1. Same prompt sent twice within 5 minutes → second is served from cache.
2. A paraphrased/overlapping prompt → shows real measured similarity
   scores and explains, in `design_doc.md`, why lexical TF-IDF does or
   doesn't catch each case.
3. A single API key exhausting its token budget → `429` with the real
   remaining budget, while other keys are unaffected.
4. The mock LLM going down → degraded (cached) responses after the
   configured timeout, or `503` if nothing suitable is cached.
5. The mock LLM recovering → proxy automatically stops serving degraded
   responses on the next request.
6. Many concurrent requests near a key's budget limit → verifies the
   actual concurrency guarantees (and documents their real limits — see
   `design_doc.md` §5).

## Configuration

Every threshold is overridable via environment variable (defaults in
`proxy/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `TOKEN_BUDGET_PER_HOUR` | 10000 | Per-key token budget |
| `BUDGET_WINDOW_SECONDS` | 3600 | Rolling window for the budget |
| `CACHE_TTL_SECONDS` | 300 | How long cached prompts stay eligible |
| `CACHE_SIMILARITY_THRESHOLD` | 0.80 | Similarity needed for a normal cache hit |
| `DEGRADED_SIMILARITY_THRESHOLD` | 0.50 | Similarity needed for a degraded-mode fallback |
| `DEGRADED_TIMEOUT_SECONDS` | 30 | Continuous-failure duration before the circuit opens |
| `MAX_RETRIES` | 3 | Retry attempts while the circuit is closed |
| `BACKOFF_BASE_SECONDS` | 0.2 | Base for exponential backoff |
| `MOCK_LLM_URL` | `http://127.0.0.1:8001` | Upstream URL the proxy calls |

## Intentionally simplified / known limitations

All in-scope for a 3-day take-home; each is discussed further in
`design_doc.md`:

- **In-memory state only** — cache, budget ledger, and circuit state are
  per-process. Running multiple proxy replicas would silo each of them.
  A shared store (Redis) is the obvious production fix.
- **TF-IDF similarity misses real paraphrases.** Different wording with
  the same meaning (e.g. "How do I reverse a linked list in Python?" vs.
  "What is the way to reverse a linked list using Python?") scores ~0.34
  and is not treated as a cache hit. See `design_doc.md` §3 — this is a
  deliberate tradeoff (false negatives preferred over false positives),
  not a bug. Sentence embeddings would fix it.
- **Token estimator is a heuristic, not a real tokenizer.** Overestimates
  on repetitive/low-entropy input (worst case: `"A"×50` → 13 estimated
  vs. 1 actual). The reserve/finalize pattern absorbs the error at the
  budget layer; a real tokenizer (`tiktoken`, etc.) would remove most of
  it. See `design_doc.md` §2.
- **No in-flight request coalescing.** Two concurrent identical
  brand-new prompts will both call the upstream (both miss the cache,
  both reserve, both call, both cache). Real systems dedupe by prompt
  hash while a call is pending.
- **Cache TTL is uniform (5 min).** During an outage longer than 5
  minutes, a key whose cache expires gets 503s. A production system might
  keep a separate longer TTL for degraded-eligible lookups.
- **Circuit breaker has no half-open state.** While open, every request
  does its own probe rather than limiting concurrent probes. Under a
  large request burst during an outage, this is more probe traffic than
  strictly necessary.
- **No auth.** The `api_key` field is treated as an opaque customer
  identifier per the assignment, not as a credential.
