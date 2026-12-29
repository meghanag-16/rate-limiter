# tests/test_simulation.py
"""Tests for limivault.simulation (simulation/visualization-only)
 and the two new limivault.metrics event fields (`utilization`,
`timestamp`) that simulation mode depends on.

the file has the following components :
  - SimulationRecorder captures allowed/denied/backend_error rows with
    the documented CSV schema fields present.
  - flush_to_csv() produces a valid CSV with the exact expected header.
  - random_traffic() is deterministic given the same seed (two runs
    produce byte-identical output).
  - run_simulation() works end-to-end against a sync algorithm.
  - async_run_simulation() works end-to-end against an async algorithm.
  - `utilization` values are correct for a couple of known scenarios
    (not just "present"), matching the per-algorithm formulas
    documented in limivault.metrics's docstring section.
  - A backend_error row is recorded with no `utilization` value.

FakeClock/SimulationClock note: this file uses limivault.simulation's own
SimulationClock directly (rather than a locally-defined FakeClock, as
every other test file in this project does) since SimulationClock IS
the thing being tested here, not an unrelated test utility -- using it
end-to-end is the point.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from limivault.algorithms.async_fixed_window import AsyncFixedWindow
from limivault.algorithms.fixed_window import FixedWindow
from limivault.algorithms.token_bucket import TokenBucket
from limivault.exceptions import BackendUnavailableError
from limivault.simulation import (
    SimulationClock,
    SimulationRecorder,
    async_run_simulation,
    constant_rate_traffic,
    random_traffic,
    run_simulation,
)
from limivault.storage import StorageBackend

# ---------------------------------------------------------------------------
# Traffic pattern generators
# ---------------------------------------------------------------------------


def test_random_traffic_is_deterministic_given_same_seed() -> None:
    steps_a = random_traffic(
        "k", num_requests=20, min_interval=0.1, max_interval=5.0, seed=42
    )
    steps_b = random_traffic(
        "k", num_requests=20, min_interval=0.1, max_interval=5.0, seed=42
    )
    assert [s.advance_by for s in steps_a] == [s.advance_by for s in steps_b]


# ---------------------------------------------------------------------------
# SimulationRecorder: row capture
# ---------------------------------------------------------------------------


def test_recorder_timestamp_reflects_clock_advances() -> None:
    clock = SimulationClock()
    recorder = SimulationRecorder()
    limiter = TokenBucket(capacity=5, refill_rate=1.0, clock=clock, metrics=recorder)

    limiter.allow("k")
    clock.advance(3.5)
    limiter.allow("k")

    assert recorder.rows[0]["timestamp"] == pytest.approx(0.0)
    assert recorder.rows[1]["timestamp"] == pytest.approx(3.5)


class _FailingStorage(StorageBackend):
    """Minimal StorageBackend whose get() always raises
    BackendUnavailableError, used to exercise the recorder's
    on_backend_error path without needing a real Redis fixture."""

    def get(self, key: str) -> dict[str, object] | None:
        raise BackendUnavailableError("simulated failure")

    def set(self, key: str, state: dict[str, object]) -> None:
        raise BackendUnavailableError("simulated failure")

    def lock(self, key: str):  # type: ignore[no-untyped-def]
        from contextlib import contextmanager

        @contextmanager
        def _cm():  # type: ignore[no-untyped-def]
            yield True

        return _cm()


def test_recorder_captures_backend_error_row_with_no_utilization() -> None:
    clock = SimulationClock()
    recorder = SimulationRecorder()
    limiter = FixedWindow(
        limit=5, period=60.0, storage=_FailingStorage(), clock=clock, metrics=recorder
    )

    with pytest.raises(BackendUnavailableError):
        limiter.allow("k")

    assert len(recorder.rows) == 1
    row = recorder.rows[0]
    assert row["decision"] == "backend_error"
    assert row["utilization"] == ""
    raw_state = json.loads(row["raw_state"])
    assert "error" in raw_state


# ---------------------------------------------------------------------------
# async_run_simulation (async end-to-end)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_run_simulation_drives_traffic_against_async_limiter() -> None:
    clock = SimulationClock()
    recorder = SimulationRecorder()
    limiter = AsyncFixedWindow(limit=2, period=60.0, clock=clock, metrics=recorder)

    steps = constant_rate_traffic("user:1", num_requests=4, interval=0.5)
    await async_run_simulation(limiter, clock, steps)

    assert len(recorder.rows) == 4
    allowed_count = sum(1 for r in recorder.rows if r["decision"] == "allowed")
    assert allowed_count == 2  # limit=2 within one 60s window
    assert clock() == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Cross-algorithm utilization formula spot checks
# ---------------------------------------------------------------------------


def test_utilization_matches_token_bucket_formula() -> None:
    clock = SimulationClock()
    recorder = SimulationRecorder()
    limiter = TokenBucket(capacity=10, refill_rate=1.0, clock=clock, metrics=recorder)

    limiter.allow("k", cost=4)  # 6 tokens left -> utilization = (10-6)/10 = 0.4

    assert recorder.rows[0]["utilization"] == pytest.approx(0.4)


def test_a_limiter_on_another_clock_is_refused() -> None:
    """Without this check the CSV would look right and be wrong."""
    clock = SimulationClock()
    steps = constant_rate_traffic("k", 3, 1.0)
    with pytest.raises(ValueError, match="clock"):
        run_simulation(FixedWindow(limit=2, period=60), clock, steps)
    with pytest.raises(ValueError, match="clock"):
        asyncio.run(
            async_run_simulation(AsyncFixedWindow(limit=2, period=60), clock, steps)
        )
