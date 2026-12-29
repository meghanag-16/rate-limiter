# tests/test_debug_logging.py
"""Test structured decision events when DEBUG logging is explicitly enabled."""

from __future__ import annotations

import logging

from structlog.testing import capture_logs

from limivault.algorithms.fixed_window import FixedWindow
from limivault.logging import configure_logging

configure_logging(level=logging.DEBUG)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


# --- Scope boundary: cost==0 and invalid cost emit NO debug event -----
# (mirrors the same documented scope boundary already tested for
# metrics in test_metrics.py -- debug logging follows the same rule:
# it only fires on the actual lock-held decision path, per every
# algorithm file's early-return structure. Checked here for
# FixedWindow as the representative case.)


def test_cost_zero_emits_no_debug_event() -> None:
    limiter = FixedWindow(limit=3, period=60.0, clock=FakeClock())
    with capture_logs() as cap:
        limiter.allow("k", cost=0)

    assert [e for e in cap if e["event"] == "fixed_window_decision"] == []


# --- Denied decisions also log (not just allowed) ----------------------


def test_denied_decision_still_emits_debug_event() -> None:
    limiter = FixedWindow(limit=1, period=60.0, clock=FakeClock())
    limiter.allow("k")  # consume the one slot

    with capture_logs() as cap:
        limiter.allow("k")

    events = [e for e in cap if e["event"] == "fixed_window_decision"]
    assert len(events) == 1
    assert events[0]["allowed"] is False
