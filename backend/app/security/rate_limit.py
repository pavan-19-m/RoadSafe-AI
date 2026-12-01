"""Redis-backed rate limiter with automatic in-memory fallback."""

import time
from collections import defaultdict, deque
from threading import Lock
from typing import Optional
from fastapi import Request
import redis
from ..core.config import get_settings
from ..core.exceptions import RateLimitError


class RateLimiter:
    def __init__(self):
        self._redis: Optional[redis.Redis] = None
        self._redis_checked = False
        self._lock = Lock()
        self._memory_windows: dict[str, deque] = defaultdict(deque)

    def _get_redis(self) -> Optional[redis.Redis]:
        if not self._redis_checked:
            self._redis_checked = True
            try:
                client = redis.Redis.from_url(get_settings().REDIS_URL, socket_connect_timeout=1)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None
        return self._redis

    def check(self, key: str, limit_per_minute: int) -> None:
        now = time.time()
        window = 60.0
        r = self._get_redis()
        if r is not None:
            try:
                pipe = r.pipeline()
                pipe.zremrangebyscore(key, 0, now - window)
                pipe.zadd(key, {f"{now}": now})
                pipe.zcard(key)
                pipe.expire(key, 65)
                _, _, count, _ = pipe.execute()
                if count > limit_per_minute:
                    raise RateLimitError(retry_after=60)
                return
            except RateLimitError:
                raise
            except Exception:
                pass

        with self._lock:
            dq = self._memory_windows[key]
            cutoff = now - window
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= limit_per_minute:
                raise RateLimitError(retry_after=60)
            dq.append(now)


rate_limiter = RateLimiter()


def rate_limit_dependency(bucket: str, limit: int):
    def _dep(request: Request) -> None:
        client_ip = request.client.host if request.client else "unknown"
        key = f"rl:{bucket}:{client_ip}"
        rate_limiter.check(key, limit)

    return _dep
