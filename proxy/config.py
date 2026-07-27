"""
Central configuration for the proxy. Every tunable lives here and can be
overridden via environment variables, per the assignment requirement that
"all thresholds and budgets should be easy to change through constants or
environment variables."
"""
import os


def _int_env(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float_env(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# --- Token-aware rate limiting ---
TOKEN_BUDGET_PER_HOUR = _int_env("TOKEN_BUDGET_PER_HOUR", 10_000)
BUDGET_WINDOW_SECONDS = _int_env("BUDGET_WINDOW_SECONDS", 3600)  # rolling window

# --- Semantic dedup cache ---
CACHE_TTL_SECONDS = _int_env("CACHE_TTL_SECONDS", 300)  # 5 minutes
CACHE_SIMILARITY_THRESHOLD = _float_env("CACHE_SIMILARITY_THRESHOLD", 0.80)
DEGRADED_SIMILARITY_THRESHOLD = _float_env("DEGRADED_SIMILARITY_THRESHOLD", 0.50)

# --- Graceful degradation ---
# How long the upstream must be failing before we start serving degraded
# (cached) responses instead of retrying. Configurable so tests don't have
# to wait a real 30 seconds.
DEGRADED_TIMEOUT_SECONDS = _float_env("DEGRADED_TIMEOUT_SECONDS", 30)
MAX_RETRIES = _int_env("MAX_RETRIES", 3)
BACKOFF_BASE_SECONDS = _float_env("BACKOFF_BASE_SECONDS", 0.2)
REQUEST_TIMEOUT_SECONDS = _float_env("REQUEST_TIMEOUT_SECONDS", 5.0)
PROBE_TIMEOUT_SECONDS = _float_env("PROBE_TIMEOUT_SECONDS", 2.0)

# --- Upstream ---
MOCK_LLM_URL = os.environ.get("MOCK_LLM_URL", "http://127.0.0.1:8001")
