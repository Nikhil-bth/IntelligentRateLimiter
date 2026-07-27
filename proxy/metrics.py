class MetricsTracker:
    def __init__(self):
        self.total_requests = 0
        self.cache_hits = 0
        self.tokens_saved = 0
        self.degraded_responses = 0
        self._estimation_errors = []

    def record_request(self) -> None:
        self.total_requests += 1

    def record_cache_hit(self, tokens_saved: int) -> None:
        self.cache_hits += 1
        self.tokens_saved += tokens_saved

    def record_degraded(self) -> None:
        self.degraded_responses += 1

    def record_estimation(self, estimated: int, actual: int) -> None:
        if actual > 0:
            pct = abs(actual - estimated) / actual * 100
            self._estimation_errors.append(pct)

    @property
    def cache_hit_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.cache_hits / self.total_requests

    @property
    def avg_estimation_error_pct(self) -> float:
        if not self._estimation_errors:
            return 0.0
        return sum(self._estimation_errors) / len(self._estimation_errors)
