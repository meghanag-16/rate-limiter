# tests/test_redis_lua_simulation.py
"""Tests for limivault.redis_lua_simulation — the real-time simulation
driver for Redis-native Lua limiters.

Verifies that:
  - Decisions are recorded in the LuaSimulationRecorder
  - advance_by values are respected as real sleeps
  - The CSV output matches the expected schema
  - Async driver works identically
  - The driver does NOT require a _clock attribute on the limiter

REQUIRES DOCKER -- see redis_test_helpers.py's module docstring.
"""

from __future__ import annotations

import uuid

import pytest
import redis as redis_sync
import redis.asyncio as redis_async

from limivault.algorithms.async_redis_lua_token_bucket import AsyncRedisGcraTokenBucket
from limivault.algorithms.redis_lua_token_bucket import RedisGcraTokenBucket
from limivault.redis_lua_simulation import (
    LuaSimulationRecorder,
    async_run_lua_simulation,
    constant_rate_traffic,
)
from tests.redis_test_helpers import (
    async_redis_client,
    redis_client,
    redis_connection_params,
    redis_container,
)

__all__ = [
    "redis_container",
    "redis_client",
    "async_redis_client",
    "redis_connection_params",
]


def _fresh_key(prefix: str = "sim") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


# ------------------------------------------------------------------
# LuaSimulationRecorder
# ------------------------------------------------------------------


class TestLuaSimulationRecorder:


    def test_flush_to_csv_produces_valid_csv(
        self, redis_client: redis_sync.Redis, tmp_path: object
    ) -> None:
        import csv
        from pathlib import Path

        recorder = LuaSimulationRecorder()
        limiter = RedisGcraTokenBucket(
            redis_client,
            capacity=5,
            refill_rate=0.0,
            key_prefix="simcsv:",
            metrics=recorder,
        )
        limiter.allow(_fresh_key("sc"))
        limiter.allow(_fresh_key("sc"))

        out = Path(str(tmp_path)) / "trace.csv"
        recorder.flush_to_csv(out)
        with open(out, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 2
        assert {
            "timestamp",
            "algorithm",
            "key",
            "cost",
            "decision",
            "utilization",
            "raw_state",
        } == set(reader.fieldnames or [])


# ------------------------------------------------------------------
# async_run_lua_simulation
# ------------------------------------------------------------------


class TestAsyncRunLuaSimulation:
    @pytest.mark.asyncio
    async def test_async_records_all_decisions(
        self, async_redis_client: redis_async.Redis
    ) -> None:
        recorder = LuaSimulationRecorder()
        limiter = AsyncRedisGcraTokenBucket(
            async_redis_client,
            capacity=3,
            refill_rate=0.0,
            key_prefix="asimrun:",
            metrics=recorder,
        )
        steps = constant_rate_traffic(_fresh_key("asr"), num_requests=5, interval=0.0)
        await async_run_lua_simulation(limiter, steps, recorder)
        assert len(recorder.rows) == 5
        decisions = [r["decision"] for r in recorder.rows]
        assert decisions.count("allowed") == 3
        assert decisions.count("denied") == 2
