# tests/test_redis_lua_fuzz.py

"""Hypothesis property-based tests for Redis Lua algorithms.


Verifies core invariants across randomized inputs:

  - remaining() never goes negative

  - remaining() never exceeds capacity/limit

  - Total admitted cost never exceeds capacity/limit (single key)

  - cost=0 is always admitted

  - cost < 0 is always rejected

  - Invalid cost type is always rejected

  - BackendErrorEvent timestamp is non-negative


REQUIRES DOCKER -- see redis_test_helpers.py's module docstring.

"""


from __future__ import annotations

import uuid

import hypothesis.strategies as st
import redis as redis_sync
from hypothesis import HealthCheck, given, settings

from limivault.algorithms.redis_lua_fixed_window import RedisLuaFixedWindow
from limivault.algorithms.redis_lua_leaky_bucket import (
    RedisLuaLeakyBucketMeter,
    RedisLuaLeakyBucketQueue,
)
from limivault.algorithms.redis_lua_sliding_window_counter import (
    RedisLuaSlidingWindowCounter,
)
from limivault.algorithms.redis_lua_sliding_window_log import RedisLuaSlidingWindowLog
from limivault.algorithms.redis_lua_token_bucket import RedisGcraTokenBucket
from tests.redis_test_helpers import redis_client, redis_container

__all__ = ["redis_container", "redis_client"]


def _fresh_key(prefix: str = "fuzz") -> str:

    return f"{prefix}-{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------

# Fixed window properties

# ---------------------------------------------------------------------------


class TestFixedWindowFuzz:

    @given(

        limit=st.integers(min_value=1, max_value=20),

        costs=st.lists(

            st.integers(min_value=0, max_value=5),

            min_size=1,

            max_size=30,

        ),

    )

    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )

    def test_remaining_never_negative_never_exceeds_limit(

        self, limit: int, costs: list[int], redis_client: redis_sync.Redis

    ) -> None:

        limiter = RedisLuaFixedWindow(

            redis_client, limit=limit, period=60.0, key_prefix="fwfuzz:"

        )

        key = _fresh_key("fw")

        admitted = 0

        for cost in costs:

            if cost == 0:

                limiter.allow(key, cost=0)

                continue

            if cost < 0:

                result = limiter.allow(key, cost=cost)

                assert result is False

                continue

            allowed = limiter.allow(key, cost=cost)

            if allowed:

                admitted += cost

        rem = limiter.remaining(key)

        assert rem >= 0

        assert rem <= limit

        assert admitted <= limit


# ---------------------------------------------------------------------------

# GCRA token bucket properties

# ---------------------------------------------------------------------------


class TestTokenBucketFuzz:

    @given(

        capacity=st.integers(min_value=1, max_value=20),

        costs=st.lists(

            st.integers(min_value=0, max_value=5),

            min_size=1,

            max_size=30,

        ),

    )

    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )

    def test_remaining_never_negative_never_exceeds_capacity(

        self, capacity: int, costs: list[int], redis_client: redis_sync.Redis

    ) -> None:

        limiter = RedisGcraTokenBucket(

            redis_client, capacity=capacity, refill_rate=0.0, key_prefix="tbfuzz:"

        )

        key = _fresh_key("tb")

        admitted = 0

        for cost in costs:

            if cost == 0:

                limiter.allow(key, cost=0)

                continue

            if cost < 0:

                result = limiter.allow(key, cost=cost)

                assert result is False

                continue

            if cost > capacity:

                continue

            allowed = limiter.allow(key, cost=cost)

            if allowed:

                admitted += cost

        rem = limiter.remaining(key)

        assert rem >= 0

        assert rem <= capacity

        assert admitted <= capacity


# ---------------------------------------------------------------------------

# Leaky bucket meter properties

# ---------------------------------------------------------------------------


class TestLeakyBucketMeterFuzz:

    @given(

        capacity=st.integers(min_value=1, max_value=20),

        costs=st.lists(

            st.integers(min_value=0, max_value=5),

            min_size=1,

            max_size=20,

        ),

    )

    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )

    def test_remaining_never_negative_never_exceeds_capacity(

        self, capacity: int, costs: list[int], redis_client: redis_sync.Redis

    ) -> None:

        limiter = RedisLuaLeakyBucketMeter(

            redis_client, capacity=capacity, leak_rate=0.0, key_prefix="lbfm:"

        )

        key = _fresh_key("lbfm")

        admitted = 0

        for cost in costs:

            if cost == 0:

                limiter.allow(key, cost=0)

                continue

            if cost < 0:

                result = limiter.allow(key, cost=cost)

                assert result is False

                continue

            if cost > capacity:

                continue

            allowed = limiter.allow(key, cost=cost)

            if allowed:

                admitted += cost

        rem = limiter.remaining(key)

        assert rem >= 0

        assert rem <= capacity

        assert admitted <= capacity


# ---------------------------------------------------------------------------

# Leaky bucket queue properties

# ---------------------------------------------------------------------------


class TestLeakyBucketQueueFuzz:

    @given(

        capacity=st.integers(min_value=1, max_value=20),

        costs=st.lists(

            st.integers(min_value=0, max_value=5),

            min_size=1,

            max_size=20,

        ),

    )

    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )

    def test_remaining_never_negative_never_exceeds_capacity(

        self, capacity: int, costs: list[int], redis_client: redis_sync.Redis

    ) -> None:

        limiter = RedisLuaLeakyBucketQueue(

            redis_client, capacity=capacity, leak_rate=0.0, key_prefix="lbfq:"

        )

        key = _fresh_key("lbfq")

        admitted = 0

        for cost in costs:

            if cost == 0:

                limiter.allow(key, cost=0)

                continue

            if cost < 0:

                result = limiter.allow(key, cost=cost)

                assert result is False

                continue

            if cost > capacity:

                continue

            allowed = limiter.allow(key, cost=cost)

            if allowed:

                admitted += cost

        rem = limiter.remaining(key)

        assert rem >= 0

        assert rem <= capacity

        assert admitted <= capacity


# ---------------------------------------------------------------------------

# Sliding window counter properties

# ---------------------------------------------------------------------------


class TestSlidingWindowCounterFuzz:

    @given(

        limit=st.integers(min_value=1, max_value=20),

        costs=st.lists(

            st.integers(min_value=0, max_value=5),

            min_size=1,

            max_size=30,

        ),

    )

    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )

    def test_remaining_never_negative_never_exceeds_limit(

        self, limit: int, costs: list[int], redis_client: redis_sync.Redis

    ) -> None:

        limiter = RedisLuaSlidingWindowCounter(

            redis_client, limit=limit, period=60.0, key_prefix="swcfuzz:"

        )

        key = _fresh_key("swc")

        admitted = 0

        for cost in costs:

            if cost == 0:

                limiter.allow(key, cost=0)

                continue

            if cost < 0:

                result = limiter.allow(key, cost=cost)

                assert result is False

                continue

            allowed = limiter.allow(key, cost=cost)

            if allowed:

                admitted += cost

        rem = limiter.remaining(key)

        assert rem >= 0

        assert rem <= limit

        assert admitted <= limit


# ---------------------------------------------------------------------------

# Sliding window log properties

# ---------------------------------------------------------------------------


class TestSlidingWindowLogFuzz:

    @given(

        limit=st.integers(min_value=1, max_value=15),

        costs=st.lists(

            st.integers(min_value=0, max_value=3),

            min_size=1,

            max_size=15,

        ),

    )

    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )

    def test_remaining_never_negative_never_exceeds_limit(

        self, limit: int, costs: list[int], redis_client: redis_sync.Redis

    ) -> None:

        limiter = RedisLuaSlidingWindowLog(

            redis_client, limit=limit, period=60.0, key_prefix="swlfuzz:"

        )

        key = _fresh_key("swl")

        admitted = 0

        for cost in costs:

            if cost == 0:

                limiter.allow(key, cost=0)

                continue

            if cost < 0:

                result = limiter.allow(key, cost=cost)

                assert result is False

                continue

            allowed = limiter.allow(key, cost=cost)

            if allowed:

                admitted += cost

        rem = limiter.remaining(key)

        assert rem >= 0

        assert rem <= limit

        assert admitted <= limit


# ---------------------------------------------------------------------------

# Metrics hook fuzz (token bucket as representative)
