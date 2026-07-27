# Design Doc: Intelligent Rate Limiter Proxy

## 1. Overview

Two services:

- **`mock_llm/`** — a fake LLM provider with deterministic failure modes,
  runtime-switchable via `POST /admin/mode`, so tests can simulate outages
  and recoveries without waiting real minutes.
- **`proxy/`** — the actual assignment: token estimation, per-key semantic
  dedup caching, token-budget rate limiting, and graceful degradation when
  the upstream is unhealthy.

All thresholds live in `proxy/config.py` and are overridable via
environment variables (see README).

---

## 2. Token estimation heuristic (no tokenizer libraries)

### Approach

`proxy/token_estimator.py` does three things with just `re` and `math`:

1. Splits the raw text into atoms: runs of letters, runs of digits, or a
   single punctuation/symbol character. This treats JSON syntax
   (`{`, `}`, `:`, `,`, `"`) as individual tokens, matching how real BPE
   tokenizers usually handle punctuation.
2. Splits each letter-run further on camelCase/PascalCase boundaries
   (snake_case is already split, since `_` is its own punctuation atom),
   because identifiers in code tend to tokenize as their sub-parts
   (`userId` → `user` + `Id`) rather than as one unit.
3. Approximates sub-word tokenization: ~4 characters per token for letter
   chunks (the commonly cited average for English BPE), ~3 characters per
   token for digit runs (numbers tend to tokenize more granularly).

### Ten sample prompts: estimate vs actual (reproducible)

Run `python -m tests.estimation_error` to regenerate. "Actual" here is the
mock LLM's own token counter (whitespace + punctuation split), which is the
ground truth this project measures error against.

| # | Text | Estimated | Actual | Error % |
|---|---|---:|---:|---:|
| 1 | `Hello, how are you today?` | 9 | 7 | 28.6% |
| 2 | `The quick brown fox jumps over the lazy dog.` | 13 | 10 | 30.0% |
| 3 | `def calculate_total(items): return sum(item.price for item in items)` | 26 | 17 | 52.9% |
| 4 | `{"name": "Alice", "age": 30, "active": true}` | 23 | 21 | 9.5% |
| 5 | `Explain quantum entanglement in simple terms for a beginner.` | 17 | 10 | 70.0% |
| 6 | `import numpy as np\nx = np.array([1,2,3])\nprint(x.sum())` | 30 | 26 | 15.4% |
| 7 | `userId, firstName, lastName = get_user_details(request)` | 20 | 10 | 100.0% |
| 8 | `A` × 50 | 13 | 1 | 1200.0% |
| 9 | `supercalifragilisticexpialidocious` | 9 | 1 | 800.0% |
| 10 | `What is 2+2? Also compute 15*37 and print the JSON result.` | 20 | 17 | 17.6% |

**Average error: 232.4%. Worst case: sample #8 (`A` × 50), estimated 13,
actual 1 — 1200% error.**

### Why the errors are so large — and what they actually mean

The headline number needs a caveat: the two counters are measuring
different things. Our estimator targets real BPE tokenizers (which
sub-word-split long words like `supercalifragilistic...` into 8–12 tokens);
the mock LLM's "actual" counter is a naive whitespace-and-punctuation
split (which treats that same word as 1 token). So the error % here reflects
**both** heuristic inaccuracy **and** the mock's own coarseness.

Concretely:

- **Sample #8 (`A` × 50) — the worst case.** The estimator chops it into
  ~13 four-char sub-word chunks; the mock treats it as one whitespace-free
  token. A real BPE tokenizer would sit somewhere in between (2–6 merged
  tokens for such a repetitive string). Our estimator overshoots because it
  has no notion of learned merges for repeated substrings — it applies the
  4-chars-per-token rule uniformly. This is the failure mode we most want
  to characterize because it's how the estimator behaves on any long
  repetitive or low-entropy input: guaranteed overestimate.
- **Sample #7 (`userId, firstName...`).** 100% error, driven by
  camelCase splitting (`userId` → `user`+`Id`, etc.). Real BPE tokenizers
  *do* sub-word-split identifiers, so our estimator is closer to reality
  than the mock's 1-word-1-token count here. Against a real tokenizer this
  error would shrink dramatically.
- **Samples #1–#4, #10.** Under ~30% error against the mock, which is
  fine for a rate-limiter's purposes.

### Deliberate skew: overestimate rather than underestimate

Where the heuristic is wrong, it's almost always wrong in the *overestimate*
direction. For a rate limiter, that's the safer failure mode: rejecting a
request slightly early is far better than silently blowing past a real
provider's per-token budget. The reserve/finalize pattern in the rate
limiter (§5) further absorbs whatever error remains, because reservations
are corrected to the actual token count once the real usage is known.

The average error % is watched over time in `/v1/metrics` via
`avg_estimation_error_pct`, so in a real deployment (with a real tokenizer
as ground truth) drift would be visible immediately.

### Other known weaknesses

- **Whitespace-attachment ignored.** Real tokenizers often encode a leading
  space as part of the next token (`" the"` vs `"the"`); we don't.
- **Rare/technical vocabulary underestimation.** Real BPE falls back to
  byte-level encoding for OOV words, which can cost more tokens per
  character than our flat 4-chars/token rule assumes.
- **Punctuation-merge underestimation is uncommon** but possible (e.g.
  `"):` might be one merged token in some tokenizers, three in ours).
- The concurrency test (`test_near_limit_concurrent_requests`) directly
  exercises how estimation error shows up at the budget boundary — see §5.

---

## 3. Semantic similarity for dedup

### Approach

`proxy/similarity.py` implements TF-IDF + cosine similarity from scratch
(`math`, `re`, `collections.Counter` only):

- Tokenize: lowercase, extract `[a-z0-9]+` runs (no stemming/stopword
  removal — deliberately simple).
- For a given API key, the "corpus" for IDF purposes is *all currently
  active (non-expired) cached prompts for that key, plus the incoming
  query*. This is recomputed per request. It keeps the implementation
  self-contained (no external corpus needed) and naturally isolates
  keys from each other.
- Cosine similarity between the query's TF-IDF vector and each cached
  entry's vector; the highest-scoring entry is the candidate match.

### Threshold choice: why 0.80 for cache-hit, 0.50 for degraded fallback

These were specified thresholds, but it's worth stating what they actually
buy you, measured directly against real prompt pairs:

| Prompt A | Prompt B | Similarity |
|---|---|---|
| "Explain what a binary search tree is." | *(identical)* | 1.00 |
| "What is the capital of France?" | "What is the capital of France, exactly?" | 0.87 |
| "Describe photosynthesis briefly." | "Describe photosynthesis briefly please." | 0.78 |
| "How do I reverse a linked list in Python?" | "What is the way to reverse a linked list using Python?" | 0.34 |
| "How do I reverse a linked list in Python?" | "Write a SQL query to join two tables." | 0.06 |

**Observation:** pure lexical TF-IDF captures *near-duplicate wording*
well (small edits, added/removed words) but does **not** capture genuine
paraphrase (different function words and sentence structure expressing
the same request). The linked-list example above is semantically
identical to a human but scores 0.34 — nowhere near either threshold.

This is a real limitation, not a bug to "fix" by lowering the threshold:
lowering it to catch that pair would also catch many unrelated-but-topically-adjacent
prompts, producing false cache hits (serving a stale/wrong answer, which
is worse than an unnecessary LLM call). We treat **false negatives (missed
cache opportunity) as the acceptable failure mode**, and false positives
(serving the wrong cached answer) as the one to avoid. A production system
wanting to catch true paraphrases would need embedding-based similarity
(e.g. sentence embeddings + cosine), not lexical TF-IDF — that's out of
scope here per the "no ML libraries" constraint, but worth flagging.

The gap between 0.50 and 0.80 (e.g. the photosynthesis pair at 0.78) is
intentionally where degraded-mode fallback lives: close enough that
serving a slightly-stale answer during an outage is a reasonable
trade for availability, but not close enough that we'd trust it as a
first-choice cache hit during normal operation.

### Interaction: dedup cache vs. degraded-mode cache

Should a response that originated from a degraded fallback be eligible to
serve future normal-mode cache hits? We decided: **yes, but transparently.**

- Fresh (upstream-succeeded) responses are stored with `degraded=False`.
- When we serve a degraded fallback, we *also* store the requesting prompt
  as a new cache entry with `degraded=True`, pointing at the same response
  text.
- On any subsequent cache hit, we return that entry's `degraded` flag
  verbatim in the response. So if a hit lands on an outage-era entry, the
  caller sees `degraded=True` even after the upstream has recovered.

This prevents **"degraded laundering"** — an outage-era stale answer
quietly becoming indistinguishable from a fresh one on subsequent hits —
while still letting the cache do its job of avoiding repeat LLM calls.
Callers can always tell from the response alone whether what they received
ever passed through degraded mode.

The propagation is verified end-to-end by
`test_degraded_flag_propagates_on_future_cache_hit` in the test suite.

---

## 4. Graceful degradation

### Mechanism

`proxy/llm_client.py` implements:

1. **Retries with exponential backoff + jitter** while the circuit is
   closed: up to `MAX_RETRIES` (default 3) attempts, backoff
   `BACKOFF_BASE_SECONDS * 2^attempt + random jitter`.
2. **A circuit breaker**: the client tracks `first_failure_at`. Once
   failures have been continuous for `DEGRADED_TIMEOUT_SECONDS` (default
   30s, but configurable — tests set it to 1s), the circuit opens.
3. **While open**, calls skip full retries and instead do a single fast
   probe (`PROBE_TIMEOUT_SECONDS`, default 2s). A successful probe closes
   the circuit immediately and that response is used as a normal (fresh)
   answer — no cache fallback is needed once the upstream is actually
   healthy again.
4. **When the probe fails**, the proxy falls back to the best cache entry
   above `DEGRADED_SIMILARITY_THRESHOLD` (0.50) for that key, if one
   exists (and marks the response `degraded: true`). If there's no
   sufficiently similar cache entry, the proxy returns `503`.

### Why fail-fast-with-probes instead of always retrying

If the upstream is genuinely down for 10 minutes and 500 requests arrive,
retrying each one 3 times with backoff would multiply load against a dead
service and add multi-second latency to every one of those 500 requests
before they could even consider a cache fallback. Failing fast (one quick
probe) once the circuit is open keeps per-request latency low during a
known outage while still detecting recovery automatically — the very next
request after the upstream comes back gets a successful probe and closes
the circuit.

### Walking through the 500-request/10-minute-outage scenario

1. Request 1 arrives while upstream is healthy → succeeds normally,
   response cached.
2. Upstream goes down. Requests 2 through N (until ~30s of continuous
   failure has elapsed) each go through the full retry/backoff cycle
   (~a few seconds worst case) before failing — these pay the full retry
   cost since we don't yet *know* it's a sustained outage rather than a
   transient blip.
3. Once 30s of continuous failure has passed, the circuit opens. All
   subsequent requests (the bulk of the 500, for the rest of the 10
   minutes) fail fast via a single ~2s probe, then immediately check the
   cache: if a similar-enough prompt was cached before the outage (or
   during it, from an earlier degraded response), they're served in
   ~2 seconds instead of ~"full retry storm" seconds. If not, they get a
   quick `503` instead of hanging on doomed retries.
4. The moment the upstream recovers, the very next request's probe
   succeeds, the circuit closes, and normal operation (including fresh
   cache population) resumes immediately — no separate health-check loop
   or manual reset needed.

### Cache TTL vs. outage duration

Cache entries expire after `CACHE_TTL_SECONDS` (5 minutes). If an outage
outlasts 5 minutes and a particular key's cache empties out entirely
during the same outage, that key's later requests will get `503` instead
of a degraded response, once the cache has nothing left above 0.50
similarity. This is a known limitation: we chose not to extend TTL
specifically during outages, to keep the cache-expiry logic simple and
uniform, but a production system might want a separate, longer TTL that
only applies to degraded-eligible lookups.

---

## 5. Rate limiting

`proxy/rate_limiter.py` uses a **rolling window** (not fixed-hour buckets)
so the budget doesn't have a "hard reset" cliff at the top of the hour,
and a **reserve → finalize/release** pattern instead of check-then-deduct:

1. On request: acquire lock, sum tokens used in the last `window` seconds,
   check `estimated_tokens <= remaining`. If not, reject with 429 and the
   real remaining budget. If yes, immediately record a *reservation*
   (using the estimate) and release the lock — this is what protects
   against two concurrent requests both seeing "enough room" for the same
   marginal budget.
2. After the real LLM response is known, the reservation is corrected to
   the *actual* token count (`finalize`).
3. On a cache hit or upstream failure, the reservation is dropped entirely
   (`release`) — no budget consumed for something that never called the
   real LLM.

### Near-limit edge case — what we actually verified

`tests/test_scenarios.py::test_near_limit_concurrent_requests` fires 10
concurrent requests against a small budget for one key and confirms:

- **What's guaranteed:** the sum of *estimated* tokens for all admitted
  (200-status) requests never exceeds the limit — the lock-protected
  reserve step is race-free.
- **What's *not* guaranteed:** the sum of *actual* tokens can slightly
  exceed the nominal limit, because several requests can each look "safely
  under budget" by estimate at reservation time, then all turn out to cost
  a bit more once the real provider responds. We measured this directly:
  with a 100-token budget, actual realized usage came out to ~126 tokens
  in one concurrent run — an overshoot proportional to the estimator's
  error, not an unbounded one.

Closing this completely would require serializing every request behind
its actual cost being known before admitting the next one, which defeats
the point of handling requests concurrently. We consider "estimate-safe,
actual-approximately-safe" the right tradeoff for a rate limiter whose
job is cost *control*, not cost *certainty to the token*.

---

## 6. What would need to change for production

- Replace the heuristic tokenizer with the real provider's tokenizer
  (e.g. `tiktoken` for OpenAI, Anthropic's public tokenizer) — the
  reserve/finalize pattern already tolerates estimation error, but real
  tokenizers remove most of it.
- Replace TF-IDF with sentence embeddings for the dedup cache, to catch
  genuine paraphrases (see §3) — would need an embedding call or a local
  model, changing the "explain in words" constraint of this exercise.
- Move the in-memory cache/ledger to a shared store (Redis) so the proxy
  can run multiple replicas without per-instance budget/cache silos.
- Extend the circuit breaker with a half-open state that limits *how
  many* concurrent probes are in flight during recovery detection, rather
  than every request each doing its own probe.
