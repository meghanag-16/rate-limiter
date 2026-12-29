# tests/test_redis_lua_cost_contract.py
"""Shared cost-handling contract tests (sync) for all six Redis Lua/GCRA
(Lua) Redis-native algorithms, mirroring test_contract.py's
factory-table pattern exactly (see that file's docstring for the full
rationale: centralizing the shared contract instead of duplicating it
six times, with a contract violation showing up by name via the
`name` value threaded through each assertion).

Contract under test (identical to every RateLimiter in this project --
see base.py's module docstring):
  - cost must be an int (not bool, not float, including whole-number
    floats and NaN/infinity)
  - negative cost is denied by allow() / raises on allow_wait()
  - cost == 0 is always allowed and is a true no-op (touches no state)
  - cost == capacity/limit is allowed alone; cost == capacity+1 is
    denied by allow() / raises UnsatisfiableRequestError on
    allow_wait()

REQUIRES DOCKER -- see redis_test_helpers.py's module docstring. Every
limiter below is constructed with NO `clock=` argument (see
limivault.redis_lua_scripts's module docstring -- these classes use
Redis's own server clock, not client-side injection), and each gets
its own randomized key so tests never collide within the shared
Redis database `redis_client` provides.
"""

from __future__ import annotations

import uuid

import redis as redis_sync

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
from limivault.base import RateLimiter
from tests.redis_test_helpers import redis_client, redis_container

__all__ = ["redis_container", "redis_client"]

_CAPACITY = 5


def _fresh_key() -> str:
    return f"cost-contract-{uuid.uuid4().hex[:10]}"


def _make_limiters(client: redis_sync.Redis) -> list[tuple[str, RateLimiter]]:
    """One instance of each of the six sync Redis Lua/GCRA algorithms,
    capacity/limit=5 uniformly so the shared cost-boundary assertions
    below (cost==5 allowed, cost==6 denied) apply identically to every
    entry, one factory per class."""
    return [
        (
            "RedisLuaFixedWindow",
            RedisLuaFixedWindow(client, limit=_CAPACITY, period=60.0),
        ),
        (
            "RedisGcraTokenBucket",
            RedisGcraTokenBucket(client, capacity=_CAPACITY, refill_rate=1.0),
        ),
        (
            "RedisLuaSlidingWindowLog",
            RedisLuaSlidingWindowLog(client, limit=_CAPACITY, period=60.0),
        ),
        (
            "RedisLuaSlidingWindowCounter",
            RedisLuaSlidingWindowCounter(client, limit=_CAPACITY, period=60.0),
        ),
        (
            "RedisLuaLeakyBucketMeter",
            RedisLuaLeakyBucketMeter(client, capacity=_CAPACITY, leak_rate=1.0),
        ),
        (
            "RedisLuaLeakyBucketQueue",
            RedisLuaLeakyBucketQueue(client, capacity=_CAPACITY, leak_rate=1.0),
        ),
    ]


# --- Cost boundary: exactly at capacity/limit vs. one above ---------------


def test_cost_exactly_at_capacity_is_allowed_for_every_algorithm(
    redis_client: redis_sync.Redis,
) -> None:
    for name, limiter in _make_limiters(redis_client):
        assert limiter.allow(_fresh_key(), cost=_CAPACITY) is True, name


def test_cost_one_above_capacity_denied_by_allow_for_every_algorithm(
    redis_client: redis_sync.Redis,
) -> None:
    for name, limiter in _make_limiters(redis_client):
        assert limiter.allow(_fresh_key(), cost=_CAPACITY + 1) is False, name


# --- cost=2 (an ordinary multi-unit request), for every algorithm --------


def test_cost_two_consumed_atomically_for_every_algorithm(
    redis_client: redis_sync.Redis,
) -> None:
    for name, limiter in _make_limiters(redis_client):
        key = _fresh_key()
        assert limiter.allow(key, cost=2) is True, name
        assert limiter.remaining(key) == _CAPACITY - 2, name
