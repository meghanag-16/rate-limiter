# src/limivault/algorithms/sliding_window_log.py
"""Sliding window log rate limiter.

additions: see fixed_window.py's module docstring for the full
rationale (metrics hook, BackendUnavailableError handling, DEBUG
logging) -- identical pattern applied here. Note the metrics snapshot
uses `entries_count` (len of the pruned log) rather than the full log
contents, deliberately -- passing the raw entries list to every metrics
event would mean every hook call carries an unbounded-size payload
proportional to `limit`, which is unnecessary for aggregate metrics.

simulation/visualization-only addition: AllowedEvent/
DeniedEvent now also carry `utilization` (here:
`final_total / self._limit`, the post-decision total admitted cost in
the trailing window relative to the configured limit -- comparable
across algorithms, see limivault.metrics module docstring's
section) and `timestamp` (the `now` value already read inside the
lock). BackendErrorEvent's `timestamp` uses a fresh `self._clock()`
call in the except-handler, per the reason documented in
fixed_window.py.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Callable

from limivault._clock import non_decreasing
from limivault.base import RateLimiter, UnsatisfiableRequestError
from limivault.exceptions import BackendUnavailableError
from limivault.logging import get_logger
from limivault.metrics import (
    AllowedEvent,
    BackendErrorEvent,
    DeniedEvent,
    MetricsHook,
    default_metrics_hook,
    emit_allowed,
    emit_backend_error,
    emit_denied,
)
from limivault.storage import InMemoryStorage, StorageBackend

_log = get_logger(__name__)

_ALGORITHM_NAME = "SlidingWindowLog"


def _reject_non_finite(value: float, name: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def _is_valid_cost_type(cost: int) -> bool:
    return isinstance(cost, int) and not isinstance(cost, bool)


class SlidingWindowLog(RateLimiter):
    """Sliding window log."""

    def __init__(
        self,
        limit: int,
        period: float,
        storage: StorageBackend | None = None,
        clock: Callable[[], float] = time.monotonic,
        metrics: MetricsHook | None = None,
    ) -> None:
        _reject_non_finite(limit, "limit")
        _reject_non_finite(period, "period")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        if period <= 0:
            raise ValueError(f"period must be positive, got {period}")
        self._limit = limit
        self._period = period
        self._storage = storage if storage is not None else InMemoryStorage()
        # 0.1.2: never let time go backwards (see limivault._clock).
        self._clock = non_decreasing(clock)
        self._metrics = metrics if metrics is not None else default_metrics_hook()

    def _load(
        self, key: str, now: float
    ) -> tuple[deque[tuple[float, int]], int, int]:
        """Return (live entries, their total cost, entries expired now).

        Entries are appended in time order under the lock, so expired ones
        are always at the left end. `total` is stored beside them, so no
        call has to scan or sum the whole window: each entry is added once
        and removed once.
        """
        state = self._storage.get(key)
        if state is None:
            return deque(), 0, 0
        entries: deque[tuple[float, int]] = state["entries"]
        total: int = state["total"]
        cutoff = now - self._period
        expired = 0
        while entries and entries[0][0] <= cutoff:
            total -= entries.popleft()[1]
            expired += 1
        # remaining()/allow_wait() prune without calling set(), so keep the
        # stored total in step with the pruned entries.
        state["total"] = total
        return entries, total, expired

    def allow(self, key: str, cost: int = 1) -> bool:
        if not _is_valid_cost_type(cost):
            return False
        if cost < 0:
            return False
        if cost == 0:
            return True

        try:
            with self._storage.lock(key):
                now = self._clock()
                entries, current_total, expired_count = self._load(key, now)
                entries_before = len(entries) + expired_count
                if current_total + cost > self._limit:
                    self._storage.set(
                        key, {"entries": entries, "total": current_total}
                    )
                    allowed = False
                    final_total = current_total
                    final_count = len(entries)
                else:
                    entries.append((now, cost))
                    self._storage.set(
                        key, {"entries": entries, "total": current_total + cost}
                    )
                    allowed = True
                    final_total = current_total + cost
                    final_count = len(entries)
        except BackendUnavailableError as exc:
            emit_backend_error(
                self._metrics,
                BackendErrorEvent(
                    algorithm=_ALGORITHM_NAME,
                    key=key,
                    cost=cost,
                    error=exc,
                    timestamp=self._clock(),
                ),
            )
            raise

        _log.debug(
            "sliding_window_log_decision",
            key=key,
            allowed=allowed,
            cost=cost,
            entries_before=entries_before,
            expired=expired_count,
            entries_count=final_count,
            total_cost_before=current_total,
            total_cost=final_total,
            limit=self._limit,
        )
        snapshot = {
            "entries_count": final_count,
            "total_cost": final_total,
            "limit": self._limit,
        }
        utilization = final_total / self._limit
        if allowed:
            emit_allowed(
                self._metrics,
                AllowedEvent(
                    algorithm=_ALGORITHM_NAME,
                    key=key,
                    cost=cost,
                    state=snapshot,
                    utilization=utilization,
                    timestamp=now,
                ),
            )
        else:
            emit_denied(
                self._metrics,
                DeniedEvent(
                    algorithm=_ALGORITHM_NAME,
                    key=key,
                    cost=cost,
                    state=snapshot,
                    utilization=utilization,
                    timestamp=now,
                ),
            )
        return allowed

    def allow_wait(self, key: str, cost: int = 1) -> float:
        if not _is_valid_cost_type(cost):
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
        with self._storage.lock(key):
            now = self._clock()
            entries, current_total, _ = self._load(key, now)
            if current_total + cost <= self._limit:
                return 0.0
            running_total = current_total
            for ts, entry_cost in entries:
                running_total -= entry_cost
                if running_total + cost <= self._limit:
                    return max(0.0, (ts + self._period) - now)
            return max(0.0, (entries[-1][0] + self._period) - now)

    def remaining(self, key: str) -> int:
        with self._storage.lock(key):
            now = self._clock()
            _, total, _ = self._load(key, now)
            return self._limit - total
