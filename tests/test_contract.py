"""The contract every limiter must share, checked on all 24 classes.

The Redis classes get a client whose every use fails, which also proves
that bad input and zero cost never reach the backend.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from typing import Any

import pytest

import limivault
from limivault import UnsatisfiableRequestError
from limivault.storage import AsyncInMemoryStorage, InMemoryStorage

_WINDOW = ["FixedWindow", "SlidingWindowLog", "SlidingWindowCounter"]
_BUCKET = ["TokenBucket", "LeakyBucketMeter", "LeakyBucketQueue"]
_REDIS_WINDOW = [f"RedisLua{name}" for name in _WINDOW]
_REDIS_BUCKET = [
    "RedisGcraTokenBucket",
    "RedisLuaLeakyBucketMeter",
    "RedisLuaLeakyBucketQueue",
]
_SYNC = _WINDOW + _BUCKET + _REDIS_WINDOW + _REDIS_BUCKET
_ALL = _SYNC + [f"Async{name}" for name in _SYNC]
_IN_MEMORY = [name for name in _ALL if "Redis" not in name]
_QUOTA = 5


class _DeadClient:
    def register_script(self, _: str) -> Any:
        def script(**_: Any) -> Any:
            raise AssertionError("the backend was contacted")

        return script


def _build(name: str, quota: Any = _QUOTA, rate: Any = 10.0, **kwargs: Any) -> Any:
    args = [_DeadClient()] if "Redis" in name else []
    return getattr(limivault, name)(*args, quota, rate, **kwargs)


def _call(limiter: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    result = getattr(limiter, method)(*args, **kwargs)
    return asyncio.run(result) if inspect.iscoroutine(result) else result


def test_every_public_algorithm_is_covered() -> None:
    from limivault import algorithms

    assert sorted(_ALL) == sorted(algorithms.__all__)


@pytest.mark.parametrize("name", _ALL)
def test_bad_quota_or_rate_is_rejected(name: str) -> None:
    for bad in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError):
            _build(name, quota=bad)
    # A rate of 0 is allowed for buckets (never refills), not for periods.
    zero_ok = "Bucket" in name
    for bad in (-1.0, math.nan, math.inf) if zero_ok else (0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            _build(name, rate=bad)


@pytest.mark.parametrize("name", _ALL)
def test_invalid_cost_is_denied_or_raises(name: str) -> None:
    limiter = _build(name)
    for cost in (-1, 0.5, 2.0, True, False, math.nan, math.inf, "1", None):
        assert _call(limiter, "allow", "k", cost=cost) is False, cost
        with pytest.raises(ValueError):
            _call(limiter, "allow_wait", "k", cost=cost)


@pytest.mark.parametrize("name", _ALL)
def test_zero_cost_and_impossible_cost(name: str) -> None:
    limiter = _build(name)
    assert _call(limiter, "allow", "k", cost=0) is True
    assert _call(limiter, "allow_wait", "k", cost=0) == 0.0
    with pytest.raises(UnsatisfiableRequestError):
        _call(limiter, "allow_wait", "k", cost=_QUOTA + 1)


@pytest.mark.parametrize("name", _IN_MEMORY)
def test_quota_is_exact_and_bad_calls_leave_no_trace(name: str) -> None:
    storage: Any = (
        AsyncInMemoryStorage() if name.startswith("Async") else InMemoryStorage()
    )
    limiter = _build(name, storage=storage, clock=lambda: 100.0)
    for cost in (0, -1, 1.5, math.nan):
        _call(limiter, "allow", "k", cost=cost)
    assert len(storage) == 0

    assert _call(limiter, "allow", "k", cost=_QUOTA + 1) is False
    assert _call(limiter, "remaining", "k") == _QUOTA
    assert _call(limiter, "allow", "k", cost=_QUOTA) is True
    assert _call(limiter, "remaining", "k") == 0
    assert _call(limiter, "allow", "k") is False
    assert _call(limiter, "remaining", "other") == _QUOTA


@pytest.mark.parametrize("name", _IN_MEMORY)
def test_idle_time_never_builds_up_extra_quota(name: str) -> None:
    now = 100.0
    limiter = _build(name, rate=1.0, clock=lambda: now)
    for _ in range(3):
        admitted = sum(_call(limiter, "allow", "k") for _ in range(3 * _QUOTA))
        assert admitted == _QUOTA
        now += 1000.0


@pytest.mark.parametrize("name", _IN_MEMORY)
def test_allow_wait_is_exact(name: str) -> None:
    """Denied just before the advised time, admitted at it."""
    now = 100.0
    limiter = _build(name, rate=2.0, clock=lambda: now)
    assert _call(limiter, "allow", "k", cost=_QUOTA)
    now += 0.3
    for cost in (1, 3):
        wait = _call(limiter, "allow_wait", "k", cost=cost)
        assert wait > 0
        start = now
        now = start + wait - 0.001
        assert _call(limiter, "allow", "k", cost=cost) is False
        now = start + wait + 1e-6
        assert _call(limiter, "allow", "k", cost=cost) is True
        if "Bucket" not in name:
            break  # the window is free again, so nothing is left to wait for


@pytest.mark.parametrize("name", ["LeakyBucketQueue", "AsyncLeakyBucketQueue"])
def test_queue_keeps_leftover_time_between_drains(name: str) -> None:
    """Calls every 0.75 s against 1 drain/s: resetting the drain time to
    `now` would lose the leftover time and admit too few."""
    now = 100.0
    limiter = _build(name, quota=2, rate=1.0, clock=lambda: now)
    assert _call(limiter, "allow", "k", cost=2)
    admitted = 0
    for _ in range(40):
        now += 0.75
        admitted += _call(limiter, "allow", "k")
    assert admitted == 30


@pytest.mark.parametrize("name", ["SlidingWindowLog", "AsyncSlidingWindowLog"])
def test_log_total_survives_reads_and_the_exact_expiry_instant(name: str) -> None:
    now = 100.0
    limiter = _build(name, rate=10.0, clock=lambda: now)
    assert _call(limiter, "allow", "k", cost=_QUOTA)
    now = 110.0  # exactly one period later: expired
    assert _call(limiter, "remaining", "k") == _QUOTA
    assert _call(limiter, "remaining", "k") == _QUOTA
    assert _call(limiter, "allow", "k", cost=_QUOTA) is True


@pytest.mark.parametrize("name", _IN_MEMORY)
def test_clock_is_read_while_the_key_is_locked(name: str) -> None:
    """Read outside the lock, a stale time could overwrite newer state."""
    storage: Any = (
        AsyncInMemoryStorage() if name.startswith("Async") else InMemoryStorage()
    )
    held: list[bool] = []

    def clock() -> float:
        lock = storage._locks.get("k")
        held.append(lock is not None and lock.locked())
        return 100.0

    limiter = _build(name, storage=storage, clock=clock)
    for method in ("allow", "allow_wait", "remaining"):
        _call(limiter, method, "k")
    assert held == [True, True, True]
