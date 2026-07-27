import asyncio
import time
import uuid
from typing import Dict, List, Optional, Tuple

from . import config


class TokenBudgetLimiter:
    """Rolling-window token budget per API key.

    Uses a reserve -> finalize/release pattern rather than a simple
    check-then-deduct, so that concurrent requests near the budget edge
    don't over-commit: tokens are reserved (using the *estimate*)
    atomically under a lock before the upstream call is made, then the
    reservation is corrected to the *actual* token count once the real
    response comes back (or released entirely if the call never
    completes, e.g. cache hit or upstream failure).
    """

    def __init__(self, limit: int = None, window: int = None):
        self.limit = limit if limit is not None else config.TOKEN_BUDGET_PER_HOUR
        self.window = window if window is not None else config.BUDGET_WINDOW_SECONDS
        # api_key -> list of [reservation_id, timestamp, tokens]
        self._ledger: Dict[str, List[list]] = {}
        self._lock = asyncio.Lock()

    def _prune_locked(self, api_key: str) -> List[list]:
        now = time.time()
        entries = self._ledger.get(api_key, [])
        entries = [e for e in entries if now - e[1] <= self.window]
        self._ledger[api_key] = entries
        return entries

    async def reserve(self, api_key: str, estimated_tokens: int) -> Tuple[Optional[str], int]:
        """Attempt to reserve `estimated_tokens`. Returns (reservation_id,
        remaining_after) on success, or (None, remaining_before) if the
        request would exceed the budget."""
        async with self._lock:
            entries = self._prune_locked(api_key)
            used = sum(e[2] for e in entries)
            remaining = self.limit - used
            if estimated_tokens > remaining:
                return None, max(0, remaining)
            reservation_id = str(uuid.uuid4())
            entries.append([reservation_id, time.time(), estimated_tokens])
            return reservation_id, remaining - estimated_tokens

    async def finalize(self, api_key: str, reservation_id: str, actual_tokens: int) -> None:
        """Correct a reservation to the real token count once known."""
        async with self._lock:
            for e in self._ledger.get(api_key, []):
                if e[0] == reservation_id:
                    e[2] = actual_tokens
                    return

    async def release(self, api_key: str, reservation_id: str) -> None:
        """Drop a reservation entirely (no tokens consumed) - used for
        cache hits and failed/degraded requests."""
        async with self._lock:
            entries = self._ledger.get(api_key, [])
            self._ledger[api_key] = [e for e in entries if e[0] != reservation_id]

    async def remaining_budget(self, api_key: str) -> int:
        async with self._lock:
            entries = self._prune_locked(api_key)
            used = sum(e[2] for e in entries)
            return max(0, self.limit - used)

    async def all_remaining(self) -> Dict[str, int]:
        async with self._lock:
            result = {}
            for key in list(self._ledger.keys()):
                entries = self._prune_locked(key)
                used = sum(e[2] for e in entries)
                result[key] = max(0, self.limit - used)
            return result
