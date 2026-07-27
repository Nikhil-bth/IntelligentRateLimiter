import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import config
from .similarity import compute_tfidf_vectors, cosine_similarity, tokenize


@dataclass
class CacheEntry:
    prompt: str
    tokens: List[str]
    response_text: str
    usage: dict
    timestamp: float
    degraded: bool


class SemanticCache:
    """Per-API-key cache of recent (prompt, response) pairs, with TF-IDF
    cosine similarity used to find near-duplicate prompts. Entries expire
    after `ttl_seconds` and are isolated per API key by construction (each
    key has its own entry list)."""

    def __init__(self, ttl_seconds: float = None):
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else config.CACHE_TTL_SECONDS
        self._store: Dict[str, List[CacheEntry]] = {}

    def _active_entries(self, api_key: str) -> List[CacheEntry]:
        now = time.time()
        entries = self._store.get(api_key, [])
        active = [e for e in entries if now - e.timestamp <= self.ttl_seconds]
        if len(active) != len(entries):
            self._store[api_key] = active
        return active

    def find_best_match(self, api_key: str, prompt: str) -> Optional[Tuple[CacheEntry, float]]:
        """Returns (entry, similarity) for the most similar *active* cache
        entry for this API key, or None if the cache is empty."""
        entries = self._active_entries(api_key)
        if not entries:
            return None

        query_tokens = tokenize(prompt)
        corpus = [e.tokens for e in entries] + [query_tokens]
        vectors = compute_tfidf_vectors(corpus)
        query_vec = vectors[-1]

        best_entry, best_sim = None, -1.0
        for entry, vec in zip(entries, vectors[:-1]):
            sim = cosine_similarity(query_vec, vec)
            if sim > best_sim:
                best_sim, best_entry = sim, entry

        if best_entry is None:
            return None
        return best_entry, best_sim

    def store(self, api_key: str, prompt: str, response_text: str, usage: dict, degraded: bool) -> None:
        entry = CacheEntry(
            prompt=prompt,
            tokens=tokenize(prompt),
            response_text=response_text,
            usage=usage,
            timestamp=time.time(),
            degraded=degraded,
        )
        self._store.setdefault(api_key, []).append(entry)
