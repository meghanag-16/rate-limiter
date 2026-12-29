# tests/test_async_fixed_window.py
"""Tests for AsyncFixedWindow.

FakeClock is defined locally in this file rather than imported from a
shared conftest, matching the project's established convention (see
summary: importing a shared FakeClock from conftest caused
sys.path collection errors on Windows).

Fixed from the first pass: import path was
`limivault.async_fixed_window`, which does not exist -- the implementation
lives in `limivault.algorithms.async_fixed_window`, matching the sync
package layout. Also: the original boundary-race and property tests
ran against plain AsyncInMemoryStorage, whose get()/set() contain no
real `await`, so asyncio.gather() rarely gave two coroutines a genuine
chance to interleave -- those tests passed even though they weren't
exercising the lock/clock-ordering the way they looked like they were.
They now run against YieldingAsyncStorage (tests/async_test_helpers.py),
which forces a real event-loop yield inside get()/set().
"""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from limivault.algorithms.async_fixed_window import AsyncFixedWindow
from tests.async_test_helpers import YieldingAsyncStorage


class FakeClock:
    """Manually-advanced clock for deterministic tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


# --- Basic unit tests -------------------------------------------------


@pytest.mark.asyncio
async def test_window_resets_after_period() -> None:
    clock = FakeClock()
    limiter = AsyncFixedWindow(limit=1, period=10.0, clock=clock)
    assert await limiter.allow("k") is True
    assert await limiter.allow("k") is False
    clock.advance(10.0)
    assert await limiter.allow("k") is True


@pytest.mark.asyncio
async def test_allow_wait_returns_time_to_next_window() -> None:
    clock = FakeClock()
    limiter = AsyncFixedWindow(limit=1, period=10.0, clock=clock)
    await limiter.allow("k")
    wait = await limiter.allow_wait("k")
    assert wait == pytest.approx(10.0)


# --- Boundary race: frozen clock + forced real interleaving -----------


@pytest.mark.asyncio
async def test_boundary_race_exact_limit_admitted() -> None:
    """All coroutines in a burst share one frozen `now` and race on a
    storage backend that forces real event-loop yields inside get()/
    set(), so this genuinely exercises the per-key lock rather than
    just checking a count that never had a chance to be wrong."""
    clock = FakeClock()
    storage = YieldingAsyncStorage()
    limiter = AsyncFixedWindow(limit=10, period=60.0, storage=storage, clock=clock)
    key = "boundary"

    results = await asyncio.gather(*[limiter.allow(key) for _ in range(25)])
    assert sum(results) == 10


@pytest.mark.asyncio
async def test_boundary_race_across_window_rollover() -> None:
    clock = FakeClock()
    storage = YieldingAsyncStorage()
    limiter = AsyncFixedWindow(limit=10, period=60.0, storage=storage, clock=clock)
    key = "boundary"

    first_burst = await asyncio.gather(*[limiter.allow(key) for _ in range(10)])
    assert sum(first_burst) == 10

    clock.advance(60.0)  # roll into the next window, deterministically

    second_burst = await asyncio.gather(*[limiter.allow(key) for _ in range(10)])
    assert sum(second_burst) == 10


# --- Concurrent property test: interleaving randomized by Hypothesis --


async def _run_concurrent_allow(
    limit: int, period: float, num_requests: int
) -> list[bool]:
    clock = FakeClock()
    storage = YieldingAsyncStorage()
    limiter = AsyncFixedWindow(limit=limit, period=period, storage=storage, clock=clock)
    return await asyncio.gather(*[limiter.allow("k") for _ in range(num_requests)])


@given(
    limit=st.integers(min_value=1, max_value=20),
    num_requests=st.integers(min_value=0, max_value=40),
)
@settings(max_examples=50)
def test_property_allowed_never_exceeds_limit(limit: int, num_requests: int) -> None:
    results = asyncio.run(_run_concurrent_allow(limit, 60.0, num_requests))
    assert sum(results) <= limit
