from typing import Dict, Optional

from pydantic import BaseModel


class ChatRequest(BaseModel):
    api_key: str
    prompt: str
    max_tokens: int = 200


class ChatResponse(BaseModel):
    text: str
    cached: bool
    degraded: bool
    estimated_tokens: int
    actual_tokens: Optional[int] = None
    similarity_score: Optional[float] = None


class MetricsResponse(BaseModel):
    cache_hit_rate: float
    total_requests: int
    tokens_saved: int
    avg_estimation_error_pct: float
    degraded_responses: int
    budget_remaining: Dict[str, int]
