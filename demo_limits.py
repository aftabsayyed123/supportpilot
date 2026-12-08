import time
from datetime import date, datetime, timezone


class TokenBucket:
    def __init__(self, capacity: int, refill_per_second: float, clock=time.monotonic):
        self.capacity = capacity
        self.rate = refill_per_second
        self.clock = clock
        self.buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> bool:
        now = self.clock()
        tokens, last = self.buckets.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1, now)
        return True


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


class DailyCap:
    def __init__(self, limit: int, today=utc_today):
        self.limit = limit
        self.today = today
        self.day: date | None = None
        self.count = 0

    def allow(self) -> bool:
        day = self.today()
        if day != self.day:
            self.day, self.count = day, 0
        if self.count >= self.limit:
            return False
        self.count += 1
        return True
