from fastapi import FastAPI, HTTPException

from . import config
from .cache import SemanticCache
from .llm_client import LLMUnavailable, ResilientLLMClient
from .metrics import MetricsTracker
from .models import ChatRequest, ChatResponse, MetricsResponse
from .rate_limiter import TokenBudgetLimiter
from .token_estimator import estimate_tokens

app = FastAPI(title="Intelligent Rate Limiter Proxy")

cache = SemanticCache()
limiter = TokenBudgetLimiter()
llm_client = ResilientLLMClient()
metrics = MetricsTracker()


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    metrics.record_request()
    api_key = req.api_key
    prompt = req.prompt
    estimated = estimate_tokens(prompt)

    # 1. Semantic dedup: is there a near-duplicate prompt from this key
    #    already cached? We compute this once and reuse it below for the
    #    degraded-mode fallback too, since the same "best match" is what
    #    we'd want to check against the lower threshold.
    match = cache.find_best_match(api_key, prompt)

    if match and match[1] > config.CACHE_SIMILARITY_THRESHOLD:
        entry, sim = match
        metrics.record_cache_hit(entry.usage.get("total_tokens", 0))
        return ChatResponse(
            text=entry.response_text,
            cached=True,
            degraded=entry.degraded,
            estimated_tokens=estimated,
            actual_tokens=None,
            similarity_score=round(sim, 4),
        )

    # 2. Rate limiting: reserve the estimated cost up front so concurrent
    #    requests near the budget edge can't both slip through.
    reservation_id, remaining = await limiter.reserve(api_key, estimated)
    if reservation_id is None:
        raise HTTPException(
            status_code=429,
            detail={"error": "budget_exceeded", "budget_remaining": remaining},
        )

    # 3. Forward to upstream with resilience (retries + circuit breaker).
    try:
        result = await llm_client.call(prompt, req.max_tokens)
        actual_tokens = result["usage"]["total_tokens"]
        await limiter.finalize(api_key, reservation_id, actual_tokens)
        metrics.record_estimation(estimated, actual_tokens)
        cache.store(api_key, prompt, result["text"], result["usage"], degraded=False)
        return ChatResponse(
            text=result["text"],
            cached=False,
            degraded=False,
            estimated_tokens=estimated,
            actual_tokens=actual_tokens,
            similarity_score=round(match[1], 4) if match else None,
        )
    except LLMUnavailable:
        # Upstream is down. Release the reservation (no tokens spent) and
        # fall back to the best cached response above the lower threshold,
        # if any exists.
        await limiter.release(api_key, reservation_id)
        if match and match[1] > config.DEGRADED_SIMILARITY_THRESHOLD:
            entry, sim = match
            metrics.record_degraded()
            # Store the served-under-degraded prompt as its own cache entry,
            # marked `degraded=True`. This means future requests that match
            # *this* prompt (rather than the original) will inherit the
            # degraded flag and report it back to the caller — preventing
            # "degraded laundering" where an outage-era answer quietly
            # becomes indistinguishable from a fresh one on subsequent hits.
            cache.store(
                api_key,
                prompt,
                entry.response_text,
                entry.usage,
                degraded=True,
            )
            return ChatResponse(
                text=entry.response_text,
                cached=True,
                degraded=True,
                estimated_tokens=estimated,
                actual_tokens=None,
                similarity_score=round(sim, 4),
            )
        raise HTTPException(
            status_code=503,
            detail="LLM unavailable and no suitable cached response found",
        )


@app.get("/v1/metrics", response_model=MetricsResponse)
async def get_metrics():
    return MetricsResponse(
        cache_hit_rate=round(metrics.cache_hit_rate, 4),
        total_requests=metrics.total_requests,
        tokens_saved=metrics.tokens_saved,
        avg_estimation_error_pct=round(metrics.avg_estimation_error_pct, 2),
        degraded_responses=metrics.degraded_responses,
        budget_remaining=await limiter.all_remaining(),
    )
