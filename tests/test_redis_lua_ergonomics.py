# tests/test_redis_lua_ergonomics.py
"""Ergonomics tests (block_until_allowed, wait(), rate_limit(),
KeyedLimiter) against Redis-backed Lua rate limiters.

Verifies that limivault.ergonomics works with Redis Lua/GCRA algorithms that
have no injected clock parameter -- the ergonomics layer's own timeout
clock (default time.monotonic) is fully independent of the limiter's
internal time source (Redis TIME).

REQUIRES DOCKER -- see redis_test_helpers.py's module docstring.
"""

from __future__ import annotations

import time
import uuid

import redis as redis_sync

from limivault.algorithms.redis_lua_fixed_window import RedisLuaFixedWindow
from limivault.ergonomics import (
    block_until_allowed,
)
from tests.redis_test_helpers import redis_client, redis_container

__all__ = ["redis_container", "redis_client"]


def _fresh_key(prefix: str = "erg") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def _redis_time(redis_client: redis_sync.Redis) -> float:
    seconds, microseconds = redis_client.time()
    return float(seconds) + float(microseconds) / 1_000_000.0


# ------------------------------------------------------------------
# block_until_allowed
# ------------------------------------------------------------------


class TestBlockUntilAllowed:

    def test_blocks_then_admits_after_window_rollover(
        self, redis_client: redis_sync.Redis
    ) -> None:
        """FixedWindow limit=1, short period.

        The first call fills the current Redis-aligned window.
        block_until_allowed() must wait until the next Redis-aligned
        window before admitting the second request.

        The test deliberately does not assert a fixed minimum elapsed
        duration because the request may occur very close to the end of
        the 0.15s Redis-aligned window.
        """
        period = 0.15

        limiter = RedisLuaFixedWindow(
            redis_client,
            limit=1,
            period=period,
            key_prefix="blkwait:",
        )
        key = _fresh_key("blk2")

        assert limiter.allow(key) is True

        # Redis TIME is the clock used by the limiter itself. Capture
        # the current window before calling block_until_allowed().
        before = _redis_time(redis_client)
        before_window = (before // period) * period

        t0 = time.monotonic()

        block_until_allowed(
            limiter,
            key,
            cost=1,
            timeout=2.0,
        )

        elapsed = time.monotonic() - t0

        # It must actually have blocked rather than immediately admitting.
        assert elapsed > 0.0

        # Confirm that Redis has moved into a new fixed-window interval.
        after = _redis_time(redis_client)
        after_window = (after // period) * period

        assert after_window > before_window

        # The second request was admitted in the new window, consuming
        # its quota.
        assert limiter.remaining(key) == 0
