"""Regression tests for the second set of 0.1.2 fixes: fractional periods,
backwards Redis clock, outage handling, timestamps, rejected commands and
the idle leaky bucket queue.

Redis TIME cannot be faked, so the clock tests replace the scripts' TIME
preamble with a fixed value and run them with EVAL.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Mapping

import pytest
import redis
import redis.exceptions

import limivault.redis_lua_scripts as scripts
from limivault import (
    AsyncLeakyBucketQueue,
    AsyncRedisLuaFixedWindow,
    AsyncRedisLuaSlidingWindowCounter,
    AsyncSlidingWindowCounter,
    BackendRejectedError,
    BackendUnavailableError,
    LeakyBucketQueue,
    RedisLuaFixedWindow,
    RedisLuaLeakyBucketMeter,
    RedisLuaSlidingWindowCounter,
    SlidingWindowCounter,
    SlidingWindowLog,
    TokenBucket,
)
from limivault.exceptions import backend_error, backend_error_kind
from limivault.metrics import AllowedEvent, BackendErrorEvent, DeniedEvent
from limivault.storage import AsyncInMemoryStorage, InMemoryStorage


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class RecordingHook:
    def __init__(self) -> None:
        self.decisions: list[AllowedEvent | DeniedEvent] = []
        self.errors: list[BackendErrorEvent] = []

    def on_allowed(self, event: AllowedEvent) -> None:
        self.decisions.append(event)

    def on_denied(self, event: DeniedEvent) -> None:
        self.decisions.append(event)

    def on_backend_error(self, event: BackendErrorEvent) -> None:
        self.errors.append(event)


def _run_at(
    client: redis.Redis, script: str, now: float, key: str, *args: float | str
) -> Any:
    preamble = f"local now = {now!r}\nlocal now_text = string.format('%.6f', now)\n"
    source = script.replace(scripts._NOW_PREAMBLE, preamble)
    assert source != script
    return client.eval(source, 1, key, *args)


def _burst(
    client: redis.Redis, script: str, now: float, key: str, quota: int, rate: float
) -> int:
    return sum(
        int(_run_at(client, script, now, key, 1, "0", quota, rate, 60)[0])
        for _ in range(2 * quota)
    )


# --- fractional periods --------------------------------------------------


@pytest.mark.parametrize("period", [0.1, 0.3, 0.7, 1.1, 1 / 3, 2.5, 60.0])
def test_previous_window_is_never_forgotten(period: float) -> None:
    for i in range(1, 300):
        clock = FakeClock((i + 0.99) * period)
        limiter = SlidingWindowCounter(10, period, clock=clock)
        assert sum(limiter.allow("k") for _ in range(20)) == 10
        clock.t = (i + 1.01) * period
        assert sum(limiter.allow("k") for _ in range(20)) == 0


def test_previous_window_is_never_forgotten_async() -> None:
    async def run() -> None:
        for i in range(1, 300):
            clock = FakeClock((i + 0.99) * 0.1)
            limiter = AsyncSlidingWindowCounter(10, 0.1, clock=clock)
            assert sum([await limiter.allow("k") for _ in range(20)]) == 10
            clock.t = (i + 1.01) * 0.1
            assert sum([await limiter.allow("k") for _ in range(20)]) == 0

    asyncio.run(run())


def test_redis_previous_window_is_never_forgotten(redis_client: redis.Redis) -> None:
    script = scripts.SLIDING_WINDOW_COUNTER
    for i in range(17985233710, 17985233740):
        key = f"frac-{i}"
        assert _burst(redis_client, script, (i + 0.99) * 0.1, key, 10, 0.1) == 10
        assert _burst(redis_client, script, (i + 1.02) * 0.1, key, 10, 0.1) == 0


# --- Redis server clock stepping back ------------------------------------


@pytest.mark.parametrize(
    "script,rate",
    [
        (scripts.FIXED_WINDOW, 10.0),
        (scripts.SLIDING_WINDOW_COUNTER, 10.0),
        (scripts.LEAKY_BUCKET_METER, 1.0),
        (scripts.LEAKY_BUCKET_QUEUE, 1.0),
        (scripts.GCRA_TOKEN_BUCKET, 1.0),
    ],
    ids=["fixed", "counter", "meter", "queue", "gcra"],
)
def test_backwards_server_clock_grants_nothing(
    redis_client: redis.Redis, script: str, rate: float
) -> None:
    admitted = [
        _burst(redis_client, script, now, "back", 5, rate)
        for now in (1000.0, 995.0, 1000.0)
    ]
    assert admitted == [5, 0, 0]


@pytest.mark.parametrize(
    "script,rate",
    [
        (scripts.FIXED_WINDOW, 10.0),
        (scripts.SLIDING_WINDOW_COUNTER, 10.0),
        (scripts.LEAKY_BUCKET_METER, 1.0),
    ],
    ids=["fixed", "counter", "meter"],
)
def test_denials_do_not_keep_a_future_key_alive(
    redis_client: redis.Redis, script: str, rate: float
) -> None:
    _burst(redis_client, script, 9_000_000.0, "future", 5, rate)
    redis_client.expire("future", 20)
    assert _burst(redis_client, script, 1000.0, "future", 5, rate) == 0
    assert 0 < int(redis_client.ttl("future")) <= 20


def test_allow_wait_agrees_when_the_server_clock_is_behind(
    redis_client: redis.Redis,
) -> None:
    ahead = time.time() + 100.0
    window = (ahead // 10) * 10
    state: Mapping[Any, Any] = {
        "window_start": window,
        "count": 5,
        "prev_count": 0,
    }
    fixed = RedisLuaFixedWindow(redis_client, 5, 10)
    counter = RedisLuaSlidingWindowCounter(redis_client, 5, 10)
    meter = RedisLuaLeakyBucketMeter(redis_client, 5, 1.0)
    redis_client.hset(fixed._data_key("k"), mapping=state)
    redis_client.hset(counter._data_key("k"), mapping=state)
    redis_client.hset(
        meter._data_key("k"), mapping={"volume": 5, "last_leak": ahead}
    )
    for limiter in (fixed, counter, meter):
        assert limiter.allow("k") is False
        assert 85.0 < limiter.allow_wait("k") < 115.0


# --- outage handling -----------------------------------------------------


def test_failed_call_does_not_contact_redis_again() -> None:
    hook = RecordingHook()
    client = redis.Redis(host="127.0.0.1", port=1)

    def no_second_call() -> Any:
        raise AssertionError("TIME was sent to a backend that just failed")

    client.time = no_second_call  # type: ignore[assignment,method-assign]
    limiter = RedisLuaFixedWindow(client, 5, 10, metrics=hook)

    def refused(**_: Any) -> Any:
        raise redis.exceptions.ConnectionError("Connection refused")

    limiter._script = refused  # type: ignore[assignment]
    before = time.time()
    with pytest.raises(BackendUnavailableError):
        limiter.allow("k")
    assert before <= hook.errors[0].timestamp <= time.time()


# --- rejected commands ---------------------------------------------------


def test_error_classification() -> None:
    wrong_type = redis.exceptions.ResponseError("WRONGTYPE ...")
    assert backend_error_kind(wrong_type) == "rejected"
    assert type(backend_error(wrong_type, "m")) is BackendRejectedError
    assert issubclass(BackendRejectedError, BackendUnavailableError)
    for down in (
        redis.exceptions.ClusterDownError("CLUSTERDOWN"),
        redis.exceptions.MasterDownError("MASTERDOWN"),
        redis.exceptions.BusyLoadingError("LOADING"),
        redis.exceptions.ConnectionError("refused"),
    ):
        assert backend_error_kind(down) == "unavailable"


def test_wrong_type_is_reported_as_rejected(redis_client: redis.Redis) -> None:
    hook = RecordingHook()
    limiter = RedisLuaFixedWindow(redis_client, 5, 10, metrics=hook)
    redis_client.set(limiter._data_key("k"), "not a hash")
    with pytest.raises(BackendRejectedError, match="WRONGTYPE"):
        limiter.allow("k")
    assert [e.kind for e in hook.errors] == ["rejected"]


# --- metrics timestamps --------------------------------------------------


def test_redis_timestamps_keep_their_fraction(redis_client: redis.Redis) -> None:
    hook = RecordingHook()
    limiter = RedisLuaFixedWindow(redis_client, 100, 60, metrics=hook)
    for _ in range(5):
        limiter.allow("k")
    stamps = [e.timestamp for e in hook.decisions]
    assert any(t % 1 for t in stamps)
    assert stamps == sorted(stamps)


@pytest.mark.asyncio
async def test_async_redis_timestamps_keep_their_fraction(
    async_redis_client: redis.asyncio.Redis,
) -> None:
    hook = RecordingHook()
    limiter = AsyncRedisLuaFixedWindow(async_redis_client, 100, 60, metrics=hook)
    for _ in range(5):
        await limiter.allow("k")
    assert any(e.timestamp % 1 for e in hook.decisions)
    await async_redis_client.aclose()


# --- idle leaky bucket queue ---------------------------------------------

_IDLE_CALLS = [(0.0, True), (10.9, True), (11.0, False), (11.89, False), (11.95, True)]


def test_idle_queue_restarts_its_drain_schedule() -> None:
    clock = FakeClock()
    queue = LeakyBucketQueue(1, 1.0, clock=clock)
    for now, expected in _IDLE_CALLS:
        clock.t = now
        assert queue.allow("k") is expected, now


def test_idle_queue_restarts_its_drain_schedule_async() -> None:
    async def run() -> None:
        clock = FakeClock()
        queue = AsyncLeakyBucketQueue(1, 1.0, clock=clock)
        for now, expected in _IDLE_CALLS:
            clock.t = now
            assert await queue.allow("k") is expected, now

    asyncio.run(run())


def test_idle_queue_restarts_its_drain_schedule_redis(
    redis_client: redis.Redis,
) -> None:
    for now, expected in _IDLE_CALLS:
        result = _run_at(
            redis_client, scripts.LEAKY_BUCKET_QUEUE, now, "q", 1, "0", 1, 1.0, 60
        )
        assert bool(result[0]) is expected, now


# --- one Redis key per limit ---------------------------------------------


def test_two_limits_on_one_user_do_not_share_state(redis_client: redis.Redis) -> None:
    hourly = RedisLuaFixedWindow(redis_client, 3, 3600)
    per_minute = RedisLuaFixedWindow(redis_client, 2, 60)
    assert [hourly.allow("u") for _ in range(4)] == [True, True, True, False]
    assert [per_minute.allow("u") for _ in range(3)] == [True, True, False]
    assert hourly.allow("u") is False


def test_equal_limits_share_state_across_instances() -> None:
    client = redis.Redis(host="127.0.0.1", port=1)
    a = RedisLuaFixedWindow(client, 3, 60)
    b = RedisLuaFixedWindow(client, 3, 60.0)
    assert a._data_key("u") == b._data_key("u")


# --- lock table: bounded, and safe when a lock is removed -----------------


def test_max_keys_bounds_locks_too() -> None:
    storage = InMemoryStorage(max_keys=100)
    limiter = TokenBucket(5, 1.0, storage=storage)
    for i in range(5000):
        limiter.allow(f"ip:{i}")
    assert storage._locks is not None and storage._lock_last_used is not None
    assert len(storage._locks) == len(storage._lock_last_used) == len(storage) == 100


def test_max_keys_bounds_locks_too_async() -> None:
    async def run() -> tuple[int, int, int]:
        storage = AsyncInMemoryStorage(max_keys=50)
        limiter = AsyncSlidingWindowCounter(5, 1.0, storage=storage)
        for i in range(1000):
            await limiter.allow(f"ip:{i}")
        return len(storage._locks), len(storage._lock_last_used), len(storage)

    assert asyncio.run(run()) == (50, 50, 50)


def test_stale_lock_still_excludes_new_callers() -> None:
    storage = InMemoryStorage(max_keys=1)
    stale = storage.lock("k")  # handed out, not acquired yet
    storage.set("k", {})
    storage.set("other", {})  # evicts "k" and removes its lock
    fresh = storage.lock("k")
    assert fresh is not stale

    entered = threading.Event()

    def use_fresh() -> None:
        with fresh:
            entered.set()

    thread = threading.Thread(target=use_fresh)
    with stale:
        thread.start()
        assert not entered.wait(0.1)  # same key, so it must wait
    assert entered.wait(5.0)
    thread.join()


def test_limit_holds_while_locks_are_constantly_evicted() -> None:
    """Every thread works on "hot" while other keys churn through a tiny
    lock table. State is kept outside the storage, so only the lock can
    keep the critical section exclusive."""
    storage = InMemoryStorage(max_keys=2)
    inside = 0
    worst = 0

    def work(n: int) -> None:
        nonlocal inside, worst
        for i in range(400):
            with storage.lock("hot"):
                inside += 1
                worst = max(worst, inside)
                time.sleep(0)
                inside -= 1
            storage.set("hot", {})
            storage.set(f"{n}-{i}", {})
            storage.set(f"{n}-{i}-b", {})

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert worst == 1


def test_async_waiter_moves_to_the_current_lock() -> None:
    async def run() -> int:
        storage = AsyncInMemoryStorage(max_keys=2)
        inside = worst = 0

        async def work(n: int) -> None:
            nonlocal inside, worst
            for i in range(100):
                async with storage.lock("hot"):
                    inside += 1
                    worst = max(worst, inside)
                    await asyncio.sleep(0)
                    inside -= 1
                await storage.set("hot", {})
                await storage.set(f"{n}-{i}", {})
                await storage.set(f"{n}-{i}-b", {})

        await asyncio.gather(*[work(n) for n in range(6)])
        return worst

    assert asyncio.run(run()) == 1


# --- sliding window log no longer scans the window ------------------------


def test_sliding_log_total_stays_correct_when_only_read() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLog(10, 10.0, clock=clock)
    assert limiter.allow("k", cost=4)
    clock.t = 5.0
    assert limiter.allow("k", cost=6)
    clock.t = 10.0  # the first entry expires, seen first by remaining()
    assert limiter.remaining("k") == 4
    assert limiter.remaining("k") == 4
    assert limiter.allow_wait("k", cost=5) == 5.0
    assert limiter.allow("k", cost=4)
    assert limiter.remaining("k") == 0


def test_redis_queue_keeps_leftover_time_between_drains(
    redis_client: redis.Redis,
) -> None:
    script, now = scripts.LEAKY_BUCKET_QUEUE, 1000.0
    assert _run_at(redis_client, script, now, "q", 2, "0", 2, 1.0, 60)[0] == 1
    admitted = 0
    for _ in range(40):
        now += 0.75
        admitted += _run_at(redis_client, script, now, "q", 1, "0", 2, 1.0, 60)[0]
    assert admitted == 30


def test_redis_idle_time_never_builds_up_extra_quota(
    redis_client: redis.Redis,
) -> None:
    for script, rate in (
        (scripts.GCRA_TOKEN_BUCKET, 1.0),
        (scripts.LEAKY_BUCKET_METER, 1.0),
        (scripts.LEAKY_BUCKET_QUEUE, 1.0),
    ):
        redis_client.flushdb()
        for now in (1000.0, 1030.0, 1059.0):
            assert _burst(redis_client, script, now, "idle", 5, rate) == 5


def _half_window_state(client: redis.Redis) -> tuple[float, dict[Any, Any]]:
    """A period that puts Redis time in the middle of a window, and a state
    whose previous window still blocks: 100 * (1 - 0.91) = 9 leaves room."""
    seconds, _ = client.time()
    period = float(seconds) / 1000.5
    return period, {"window_start": 1000 * period, "count": 0, "prev_count": 100}


def test_redis_counter_wait_covers_the_previous_window(
    redis_client: redis.Redis,
) -> None:
    period, state = _half_window_state(redis_client)
    limiter = RedisLuaSlidingWindowCounter(redis_client, 10, period)
    redis_client.hset(limiter._data_key("k"), mapping=state)
    assert limiter.allow("k") is False
    assert limiter.allow_wait("k") == pytest.approx(0.41 * period, rel=1e-3)


@pytest.mark.asyncio
async def test_async_redis_counter_wait_covers_the_previous_window(
    async_redis_client: redis.asyncio.Redis, redis_client: redis.Redis
) -> None:
    period, state = _half_window_state(redis_client)
    limiter = AsyncRedisLuaSlidingWindowCounter(async_redis_client, 10, period)
    redis_client.hset(limiter._data_key("k"), mapping=state)
    assert await limiter.allow("k") is False
    assert await limiter.allow_wait("k") == pytest.approx(0.41 * period, rel=1e-3)
    await async_redis_client.aclose()
