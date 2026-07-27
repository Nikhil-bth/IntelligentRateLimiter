"""
Required test scenarios for the Intelligent Rate Limiter.

Both the mock LLM service and the proxy are started as real servers
(via uvicorn, in background threads) so these are true end-to-end
integration tests over real HTTP, exactly like the two services would
talk to each other in production.
"""
import concurrent.futures
import os
import threading
import time

# Must be set before `proxy.config` (and anything importing it) is loaded,
# so tests don't wait a real 30 seconds for degraded mode to kick in.
os.environ.setdefault("DEGRADED_TIMEOUT_SECONDS", "1")
os.environ.setdefault("BACKOFF_BASE_SECONDS", "0.05")

MOCK_PORT = 8091
PROXY_PORT = 8092
os.environ["MOCK_LLM_URL"] = f"http://127.0.0.1:{MOCK_PORT}"

import httpx
import pytest
import uvicorn

from mock_llm.main import app as mock_app
from proxy import config as proxy_config
from proxy.main import app as proxy_app
from proxy.main import cache, limiter, llm_client, metrics

MOCK_BASE = f"http://127.0.0.1:{MOCK_PORT}"
PROXY_BASE = f"http://127.0.0.1:{PROXY_PORT}"


def _run_server(app, port):
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def _wait_until_up(url, attempts=100):
    for _ in range(attempts):
        try:
            httpx.get(url, timeout=0.5)
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"Server at {url} did not start in time")


@pytest.fixture(scope="session", autouse=True)
def run_servers():
    mock_server, mock_thread = _run_server(mock_app, MOCK_PORT)
    proxy_server, proxy_thread = _run_server(proxy_app, PROXY_PORT)
    _wait_until_up(f"{MOCK_BASE}/admin/mode")
    _wait_until_up(f"{PROXY_BASE}/v1/metrics")
    yield
    mock_server.should_exit = True
    proxy_server.should_exit = True
    mock_thread.join(timeout=2)
    proxy_thread.join(timeout=2)


def set_mock_mode(mode: str):
    r = httpx.post(f"{MOCK_BASE}/admin/mode", json={"mode": mode}, timeout=2)
    r.raise_for_status()


@pytest.fixture(autouse=True)
def reset_state():
    set_mock_mode("normal")
    cache._store.clear()
    limiter._ledger.clear()
    limiter.limit = proxy_config.TOKEN_BUDGET_PER_HOUR
    llm_client.state = "closed"
    llm_client.first_failure_at = None
    metrics.total_requests = 0
    metrics.cache_hits = 0
    metrics.tokens_saved = 0
    metrics.degraded_responses = 0
    metrics._estimation_errors = []
    yield


@pytest.fixture
def client():
    with httpx.Client(base_url=PROXY_BASE, timeout=10) as c:
        yield c


# ---------------------------------------------------------------------
# 1. Same prompt twice within 5 minutes -> second response is cached
# ---------------------------------------------------------------------
def test_repeat_prompt_returns_cached(client):
    payload = {"api_key": "key_repeat", "prompt": "Explain what a binary search tree is."}
    r1 = client.post("/v1/chat", json=payload)
    assert r1.status_code == 200
    assert r1.json()["cached"] is False

    r2 = client.post("/v1/chat", json=payload)
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["cached"] is True
    assert body2["degraded"] is False
    assert body2["similarity_score"] >= 0.99
    assert body2["actual_tokens"] is None


# ---------------------------------------------------------------------
# 2. Paraphrased / overlapping prompt: show similarity behavior and
#    discuss whether it is desirable.
# ---------------------------------------------------------------------
def test_near_duplicate_prompt_is_cached(client):
    """Small wording changes (a trailing word added) keep enough lexical
    overlap to clear the 0.80 threshold -> desirable cache reuse."""
    client.post("/v1/chat", json={"api_key": "key_para1", "prompt": "What is the capital of France?"})
    r = client.post(
        "/v1/chat",
        json={"api_key": "key_para1", "prompt": "What is the capital of France, exactly?"},
    )
    body = r.json()
    assert body["similarity_score"] > 0.80
    assert body["cached"] is True


def test_semantic_paraphrase_is_not_cached(client):
    """A genuine paraphrase (different function words/structure, same
    meaning) scores well below 0.80 under pure TF-IDF, so it is NOT served
    from cache -- a real LLM call is made instead. This is the known
    TF-IDF limitation discussed in design_doc.md: lexical overlap != semantic
    equivalence, so some cacheable near-duplicates are missed (a false
    negative). This is the safer failure mode: serving a stale answer for a
    request that turned out to differ (a false positive) would be worse
    than an unnecessary cache miss."""
    client.post(
        "/v1/chat",
        json={"api_key": "key_para2", "prompt": "How do I reverse a linked list in Python?"},
    )
    r = client.post(
        "/v1/chat",
        json={"api_key": "key_para2", "prompt": "What is the way to reverse a linked list using Python?"},
    )
    body = r.json()
    assert body["similarity_score"] < 0.80
    assert body["cached"] is False


def test_unrelated_prompt_not_cached(client):
    client.post("/v1/chat", json={"api_key": "key_unrel", "prompt": "Summarize the plot of Romeo and Juliet."})
    r = client.post("/v1/chat", json={"api_key": "key_unrel", "prompt": "Write a SQL query to join two tables."})
    assert r.json()["cached"] is False


# ---------------------------------------------------------------------
# 3. Budget exhaustion for one key
# ---------------------------------------------------------------------
def test_budget_exhaustion_returns_429(client):
    huge_prompt = "word " * 20000  # estimates to well over 10,000 tokens
    r = client.post("/v1/chat", json={"api_key": "key_budget", "prompt": huge_prompt})
    assert r.status_code == 429
    detail = r.json()["detail"]
    assert detail["error"] == "budget_exceeded"
    assert "budget_remaining" in detail


def test_budget_is_isolated_per_key(client):
    huge_prompt = "word " * 20000
    r1 = client.post("/v1/chat", json={"api_key": "key_a", "prompt": huge_prompt})
    assert r1.status_code == 429
    # A different key should be unaffected.
    r2 = client.post("/v1/chat", json={"api_key": "key_b", "prompt": "hello there"})
    assert r2.status_code == 200


# ---------------------------------------------------------------------
# 4. Mock LLM down -> degraded mode after configured timeout
# ---------------------------------------------------------------------
def test_degraded_mode_after_timeout(client):
    api_key = "key_degraded"
    # Prime the cache with something close enough to fall back on later
    # (~0.78 similarity per manual measurement: above the 0.50 degraded
    # threshold, below the 0.80 dedup threshold).
    r0 = client.post("/v1/chat", json={"api_key": api_key, "prompt": "Describe photosynthesis briefly."})
    assert r0.status_code == 200

    set_mock_mode("down")
    r1 = client.post(
        "/v1/chat",
        json={"api_key": api_key, "prompt": "Describe photosynthesis briefly please."},
    )
    body = r1.json()
    assert body["degraded"] is True
    assert body["cached"] is True
    assert body["similarity_score"] > proxy_config.DEGRADED_SIMILARITY_THRESHOLD


def test_degraded_mode_with_no_cache_returns_503(client):
    set_mock_mode("down")
    r = client.post("/v1/chat", json={"api_key": "key_no_cache", "prompt": "A brand new prompt with nothing cached."})
    assert r.status_code == 503


# ---------------------------------------------------------------------
# 4b. Degraded flag propagates: a cache hit built on a degraded response
#     must itself report degraded=true, even after the upstream recovers.
# ---------------------------------------------------------------------
def test_degraded_flag_propagates_on_future_cache_hit(client):
    api_key = "key_prop"
    # Prime the cache with a fresh (non-degraded) entry.
    client.post("/v1/chat", json={"api_key": api_key, "prompt": "Describe photosynthesis briefly."})

    # Take the upstream down and serve a degraded fallback for a near-match.
    set_mock_mode("down")
    degraded_prompt = "Describe photosynthesis briefly please."
    r_deg = client.post("/v1/chat", json={"api_key": api_key, "prompt": degraded_prompt})
    assert r_deg.json()["degraded"] is True

    # Bring the upstream back up. The exact degraded prompt is now cached
    # (with degraded=True). Re-sending it should hit the cache and report
    # the degraded flag, NOT silently launder into a fresh-looking answer.
    set_mock_mode("normal")
    r_hit = client.post("/v1/chat", json={"api_key": api_key, "prompt": degraded_prompt})
    body = r_hit.json()
    assert body["cached"] is True
    assert body["degraded"] is True, (
        "A cache hit built on a degraded response must inherit degraded=True"
    )


# ---------------------------------------------------------------------
# 5. Mock LLM recovers -> proxy stops serving degraded responses
# ---------------------------------------------------------------------
def test_recovery_after_downtime(client):
    api_key = "key_recover"
    client.post("/v1/chat", json={"api_key": api_key, "prompt": "Describe photosynthesis briefly."})

    set_mock_mode("down")
    r1 = client.post(
        "/v1/chat",
        json={"api_key": api_key, "prompt": "Describe photosynthesis briefly please."},
    )
    assert r1.json()["degraded"] is True

    set_mock_mode("normal")
    r2 = client.post(
        "/v1/chat",
        json={"api_key": api_key, "prompt": "Tell me something completely different about volcanoes."},
    )
    body2 = r2.json()
    assert body2["degraded"] is False
    assert body2["cached"] is False
    assert body2["actual_tokens"] is not None


# ---------------------------------------------------------------------
# 6. Near-limit / concurrent requests for the same key
# ---------------------------------------------------------------------
def test_near_limit_concurrent_requests():
    """Fires many concurrent requests against a small budget for a single
    key.

    The reserve-then-finalize locking in TokenBudgetLimiter guarantees no
    over-commitment on the *estimate*: the sum of estimated tokens for
    admitted requests never exceeds the limit, and requests are rejected
    with 429 once the estimated cost would exceed what's left.

    It does NOT guarantee the sum of *actual* tokens stays under the limit,
    because reservations are made against the estimate and only corrected
    to the actual count afterwards. If the heuristic underestimates,
    several concurrent requests can each look "safely" under budget by
    estimate, then all turn out to cost a bit more once the real provider
    responds -- pushing the realized total slightly over the limit. This is
    a genuine, documented tradeoff (see design_doc.md, "Near-limit edge
    case"), not a hidden bug: closing it completely would require
    serializing every request until its actual cost is known, which
    defeats the purpose of handling requests concurrently.
    """
    limiter.limit = 100  # small budget: guarantees some requests get rejected
    api_key = "key_concurrent"

    def send(i):
        with httpx.Client(base_url=PROXY_BASE, timeout=10) as c:
            return c.post(
                "/v1/chat",
                json={"api_key": api_key, "prompt": f"unique concurrent prompt number {i} about topic {i}"},
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(send, range(10)))

    statuses = [r.status_code for r in results]
    assert all(s in (200, 429) for s in statuses)
    assert any(s == 429 for s in statuses)  # budget should actually run out

    successes = [r.json() for r in results if r.status_code == 200]
    total_estimated = sum(r["estimated_tokens"] for r in successes)
    total_actual = sum(r["actual_tokens"] for r in successes if r["actual_tokens"] is not None)

    # The invariant we actually guarantee: no request is admitted whose
    # *estimate* alone would exceed the remaining budget at reservation time.
    assert total_estimated <= limiter.limit
    # The realized total may exceed the limit by the cumulative estimation
    # error across admitted requests, but should not run away arbitrarily
    # far past it.
    assert total_actual <= limiter.limit * 2
