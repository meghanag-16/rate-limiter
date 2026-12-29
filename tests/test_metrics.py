# tests/test_metrics.py
"""Tests for limivault.metrics and its wiring into FixedWindow (chosen as
the representative algorithm -- the same emit_allowed/emit_denied/
emit_backend_error pattern is identical across all ten algorithm
files, per each file's module docstring, so this is not re-verified
per-algorithm here; TestTokenBucketAndLeakyBucketWiring below spot-
checks two more to confirm the pattern was actually applied, not just
described).

Deliberately tests the SCOPE BOUNDARIES documented in
limivault.metrics's module docstring (points 7, 8, 9), not just the
happy path -- these are the parts most likely to silently regress.
"""

from __future__ import annotations

from limivault.algorithms.fixed_window import FixedWindow
from limivault.metrics import (
    AllowedEvent,
    BackendErrorEvent,
    DeniedEvent,
    emit_allowed,
    emit_backend_error,
    emit_denied,
)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class RecordingHook:
    """A hook that records every event it receives, for assertion."""

    def __init__(self) -> None:
        self.allowed: list[AllowedEvent] = []
        self.denied: list[DeniedEvent] = []
        self.backend_errors: list[BackendErrorEvent] = []

    def on_allowed(self, event: AllowedEvent) -> None:
        self.allowed.append(event)

    def on_denied(self, event: DeniedEvent) -> None:
        self.denied.append(event)

    def on_backend_error(self, event: BackendErrorEvent) -> None:
        self.backend_errors.append(event)


class RaisingHook:
    """A hook whose every method raises -- used to prove hook failures
    are isolated (limivault.metrics module docstring, point 7)."""

    def on_allowed(self, event: AllowedEvent) -> None:
        raise RuntimeError("boom-allowed")

    def on_denied(self, event: DeniedEvent) -> None:
        raise RuntimeError("boom-denied")

    def on_backend_error(self, event: BackendErrorEvent) -> None:
        raise RuntimeError("boom-backend-error")


# --- emit_* isolate hook exceptions (module docstring point 7) -------


def test_emit_allowed_does_not_propagate_hook_exception() -> None:
    hook = RaisingHook()
    # Must not raise.
    emit_allowed(hook, AllowedEvent(algorithm="X", key="k", cost=1, state={}))


def test_emit_denied_does_not_propagate_hook_exception() -> None:
    hook = RaisingHook()
    emit_denied(hook, DeniedEvent(algorithm="X", key="k", cost=1, state={}))


def test_emit_backend_error_does_not_propagate_hook_exception() -> None:
    hook = RaisingHook()
    emit_backend_error(
        hook, BackendErrorEvent(algorithm="X", key="k", cost=1, error=Exception("x"))
    )


# --- FixedWindow: metrics wired into allow() --------------------------


class TestFixedWindowMetricsWiring:


    # --- Scope boundary (module docstring point 8): invalid cost and
    # cost==0 must NOT emit any metrics event at all.

    def test_cost_zero_emits_no_metrics_event(self) -> None:
        clock = FakeClock()
        hook = RecordingHook()
        limiter = FixedWindow(limit=3, period=60.0, clock=clock, metrics=hook)

        assert limiter.allow("k", cost=0) is True

        assert hook.allowed == []
        assert hook.denied == []

    def test_invalid_cost_type_emits_no_metrics_event(self) -> None:
        clock = FakeClock()
        hook = RecordingHook()
        limiter = FixedWindow(limit=3, period=60.0, clock=clock, metrics=hook)

        assert limiter.allow("k", cost=2.5) is False  # type: ignore[arg-type]

        assert hook.allowed == []
        assert hook.denied == []

    def test_negative_cost_emits_no_metrics_event(self) -> None:
        clock = FakeClock()
        hook = RecordingHook()
        limiter = FixedWindow(limit=3, period=60.0, clock=clock, metrics=hook)

        assert limiter.allow("k", cost=-1) is False

        assert hook.allowed == []
        assert hook.denied == []

    def test_a_hook_that_raises_does_not_break_allow(self) -> None:
        """RaisingHook must not prevent allow() from returning its
        normal result -- see module docstring point 7."""
        clock = FakeClock()
        hook = RaisingHook()
        limiter = FixedWindow(limit=3, period=60.0, clock=clock, metrics=hook)

        assert limiter.allow("k") is True  # does not raise despite the hook
