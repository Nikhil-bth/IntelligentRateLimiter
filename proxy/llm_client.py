import asyncio
import random
import time

import httpx

from . import config


class LLMUnavailable(Exception):
    """Raised when the upstream could not be reached / returned an error
    after exhausting retries (or immediately, while the circuit is open)."""


class ResilientLLMClient:
    """Wraps calls to the mock LLM with:

    - Exponential backoff + jitter, up to `config.MAX_RETRIES` attempts,
      while the circuit is CLOSED (normal operation).
    - A simple circuit breaker: once failures have been continuous for
      `degraded_threshold` seconds, the circuit OPENs and subsequent calls
      fail fast with a single lightweight probe (no full retry storm)
      instead of retrying repeatedly against a known-dead upstream.
    - Automatic recovery: while OPEN, every call still attempts one quick
      probe; the first successful probe closes the circuit again.
    """

    def __init__(self, base_url: str = None, degraded_threshold: float = None):
        self.base_url = base_url or config.MOCK_LLM_URL
        self.degraded_threshold = (
            degraded_threshold if degraded_threshold is not None else config.DEGRADED_TIMEOUT_SECONDS
        )
        self.state = "closed"  # "closed" | "open"
        self.first_failure_at = None
        self._lock = asyncio.Lock()

    async def _post(self, prompt: str, max_tokens: int, timeout: float) -> dict:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{self.base_url}/v1/completions",
                json={"prompt": prompt, "max_tokens": max_tokens},
            )
            resp.raise_for_status()
            return resp.json()

    async def _record_failure(self) -> None:
        async with self._lock:
            now = time.time()
            if self.first_failure_at is None:
                self.first_failure_at = now
            if self.state == "closed" and (now - self.first_failure_at) >= self.degraded_threshold:
                self.state = "open"

    async def _record_success(self) -> None:
        async with self._lock:
            self.first_failure_at = None
            self.state = "closed"

    async def call(self, prompt: str, max_tokens: int = 200) -> dict:
        if self.state == "open":
            # Fail fast, but keep probing so we notice recovery.
            try:
                result = await self._post(prompt, max_tokens, timeout=config.PROBE_TIMEOUT_SECONDS)
                await self._record_success()
                return result
            except Exception as exc:
                await self._record_failure()
                raise LLMUnavailable(f"circuit open: {exc}") from exc

        last_exc = None
        for attempt in range(config.MAX_RETRIES):
            try:
                result = await self._post(prompt, max_tokens, timeout=config.REQUEST_TIMEOUT_SECONDS)
                await self._record_success()
                return result
            except Exception as exc:
                last_exc = exc
                await self._record_failure()
                if self.state == "open":
                    break  # threshold exceeded mid-retry; stop retrying, fail now
                backoff = config.BACKOFF_BASE_SECONDS * (2 ** attempt) + random.uniform(0, 0.1)
                await asyncio.sleep(backoff)
        raise LLMUnavailable(str(last_exc))
