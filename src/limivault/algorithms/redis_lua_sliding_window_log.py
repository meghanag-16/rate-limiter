# src/limivault/algorithms/redis_lua_sliding_window_log.py
"""RedisLuaSlidingWindowLog -- Redis Lua Redis-native sliding
window log, backed by a Redis Sorted Set instead of a Python list. See
redis_lua_token_bucket.py and limivault.redis_lua_scripts's module
docstring ("KNOWN, DOCUMENTED GAP -- SlidingWindowLog remains O(n) per
call") for the full design rationale, including v2's shared-Redis-
server-clock change.

This is NOT an asymptotic fix for the O(n) scan/trim/sum
changes_needed.txt flagged -- see limivault.redis_lua_scripts's module
docstring. What changes here: 4 round trips collapse to 1 for allow(),
and the scan/trim/sum runs as native Redis Sorted Set C-code instead
of a Python list comprehension inside a held lock.

allow_wait() reads the raw Sorted Set directly (ZREMRANGEBYSCORE +
ZRANGE, no script) plus the Redis server's current time, and
reproduces sliding_window_log.py's exact wait derivation in Python.
This is the SHARPEST non-atomicity example in this whole family --
two separate Redis operations happen before any Python-side math even
starts, widening the window in which a concurrent write can change
what the estimate was based on. See limivault.redis_lua_scripts's module
docstring for the full restatement.

NO TESTS SHIP INLINE WITH THIS FILE -- see tests/test_redis_lua_*.py.
"""

from __future__ import annotations

import time
import uuid
from typing import cast

import redis
import redis.exceptions

from limivault.algorithms._redis_lua_base import (
    emit_decision,
    emit_error,
    is_valid_cost_type,
    log_decision,
    redis_key,
    reject_non_finite,
    validate_ttl_seconds,
)
from limivault.base import RateLimiter, UnsatisfiableRequestError
from limivault.exceptions import backend_error
from limivault.logging import get_logger
from limivault.metrics import MetricsHook, default_metrics_hook
from limivault.redis_lua_scripts import (
    DEFAULT_KEY_PREFIX,
    SLIDING_WINDOW_LOG,
    TTL_BUFFER_SECONDS,
)

_CATCHABLE_BACKEND_ERRORS = (redis.exceptions.RedisError, OSError)
_ALGORITHM_NAME = "RedisLuaSlidingWindowLog"
_log = get_logger(__name__)


def _server_time(client: "redis.Redis") -> float:
    seconds, microseconds = client.time()
    return float(seconds) + float(microseconds) / 1_000_000.0


def _parse_cost(member: bytes | str) -> int:
    text = member.decode("utf-8") if isinstance(member, bytes) else member
    return int(text.split(":", 1)[0])


class RedisLuaSlidingWindowLog(RateLimiter):
    """Sync, Redis-native, Lua-atomic sliding window log (ZSET-backed)."""

    def __init__(
        self,
        client: "redis.Redis",
        limit: int,
        period: float,
        key_prefix: str = DEFAULT_KEY_PREFIX,
        ttl_seconds: float | None = None,
        metrics: MetricsHook | None = None,
    ) -> None:
        reject_non_finite(limit, "limit")
        reject_non_finite(period, "period")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        if period <= 0:
            raise ValueError(f"period must be positive, got {period}")
        self._client = client
        self._limit = limit
        self._period = period
        self._key_prefix = key_prefix
        self._ttl_seconds = (
            ttl_seconds if ttl_seconds is not None else period * 2 + TTL_BUFFER_SECONDS
        )
        validate_ttl_seconds(self._ttl_seconds)
        self._script = client.register_script(SLIDING_WINDOW_LOG)
        self._metrics = metrics if metrics is not None else default_metrics_hook()

    def _data_key(self, key: str) -> str:
        return redis_key(
            self._key_prefix, "sw_log", self._limit, self._period, key
        )

    def allow(self, key: str, cost: int = 1) -> bool:
        if not is_valid_cost_type(cost):
            return False
        if cost < 0:
            return False
        if cost == 0:
            return True
        suffix = uuid.uuid4().hex
        try:
            result = self._script(
                keys=[self._data_key(key)],
                args=[cost, "0", self._limit, self._period, self._ttl_seconds, suffix],
            )
        except _CATCHABLE_BACKEND_ERRORS as exc:
            # Local clock on purpose: do not call the backend that just failed.
            error_ts = time.time()
            emit_error(
                self._metrics,
                algorithm=_ALGORITHM_NAME,
                key=key,
                cost=cost,
                error=exc,
                timestamp=error_ts,
            )
            raise backend_error(
                exc,
                f"Redis backend unavailable while running script for key {key!r}"
            ) from exc
        allowed = bool(int(result[0]))
        remaining = int(result[2])
        now = float(result[3])
        utilization = (self._limit - remaining) / self._limit
        snapshot = {"remaining": remaining, "limit": self._limit}
        log_decision(
            _log,
            "redis_lua_sliding_window_log_decision",
            key=key,
            allowed=allowed,
            cost=cost,
            remaining=remaining,
            limit=self._limit,
        )
        emit_decision(
            self._metrics,
            algorithm=_ALGORITHM_NAME,
            key=key,
            cost=cost,
            allowed=allowed,
            state=snapshot,
            utilization=utilization,
            timestamp=now,
        )
        return allowed

    def allow_wait(self, key: str, cost: int = 1) -> float:
        if not is_valid_cost_type(cost):
            raise ValueError(
                f"cost must be an int, got {type(cost).__name__}: {cost!r}"
            )
        if cost < 0:
            raise ValueError(f"cost must be non-negative, got {cost}")
        if cost == 0:
            return 0.0
        if cost > self._limit:
            raise UnsatisfiableRequestError(
                f"cost {cost} exceeds sliding window log limit {self._limit}; "
                "can never be satisfied regardless of wait time"
            )
        try:
            now = _server_time(self._client)
            cutoff = now - self._period
            self._client.zremrangebyscore(self._data_key(key), "-inf", cutoff)
            raw_entries = self._client.zrange(
                self._data_key(key), 0, -1, withscores=True
            )
        except _CATCHABLE_BACKEND_ERRORS as exc:
            raise backend_error(
                exc,
                f"Redis backend unavailable while reading key {key!r}"
            ) from exc

        typed_entries = cast(list[tuple[bytes | str, float]], raw_entries)
        entries = [(ts, _parse_cost(member)) for member, ts in typed_entries]
        current_total = sum(c for _, c in entries)
        if current_total + cost <= self._limit:
            return 0.0

        sorted_entries = sorted(entries, key=lambda e: e[0])
        running_total = current_total
        for ts, entry_cost in sorted_entries:
            running_total -= entry_cost
            if running_total + cost <= self._limit:
                return max(0.0, (ts + self._period) - now)
        return max(0.0, (sorted_entries[-1][0] + self._period) - now)

    def remaining(self, key: str) -> int:
        try:
            result = self._script(
                keys=[self._data_key(key)],
                args=[0, "1", self._limit, self._period, self._ttl_seconds, ""],
            )
        except _CATCHABLE_BACKEND_ERRORS as exc:
            raise backend_error(
                exc,
                f"Redis backend unavailable while reading key {key!r}"
            ) from exc
        return int(result[2])
