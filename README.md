# limivault

Rate limiting for Python 3.12+: six algorithms, sync and async, in memory or on Redis.

[![CI](https://github.com/meghanag-16/rate-limiter/actions/workflows/ci.yml/badge.svg)](https://github.com/meghanag-16/rate-limiter/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/limivault)](https://pypi.org/project/limivault/)
[![Python versions](https://img.shields.io/pypi/pyversions/limivault)](https://pypi.org/project/limivault/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/meghanag-16/rate-limiter/blob/main/LICENSE)

[Changelog](https://github.com/meghanag-16/rate-limiter/blob/main/CHANGELOG.md)

## Install

```sh
pip install limivault
```

## Quick start

```python
from limivault import FixedWindow

limiter = FixedWindow(limit=100, period=60)
allowed = limiter.allow("user-123")
```

Every limiter has the same three methods:

| Method | Result |
| --- | --- |
| `allow(key, cost=1)` | `True` if admitted, `False` if denied. Invalid costs are denied. |
| `allow_wait(key, cost=1)` | Seconds until the request would fit. Raises `ValueError` for an invalid cost and `UnsatisfiableRequestError` if it can never fit. |
| `remaining(key)` | Whole units left, without using any. |

To wait instead of being denied, use `with limiter.wait("user-123"):` or the `rate_limit` decorator. Async classes have the same names with an `Async` prefix, for example `AsyncFixedWindow`.

## Redis

Use a Redis limiter when several processes or machines must share one limit.

```python
import redis
from limivault import (
    BackendBusyError,
    BackendRejectedError,
    BackendUnavailableError,
    RedisGcraTokenBucket,
)

# A blocking pool waits briefly for a free connection
# instead of failing instantly when a burst uses them all.
pool = redis.BlockingConnectionPool.from_url(
    "redis://localhost:6379", max_connections=20, timeout=2
)
client = redis.Redis(connection_pool=pool)
limiter = RedisGcraTokenBucket(client, capacity=100, refill_rate=10)

try:
    allowed = limiter.allow("user-123")
except (BackendBusyError, BackendRejectedError):
    allowed = False    # Redis is up: never fail open here
except BackendUnavailableError:
    allowed = True     # Redis is down: your choice (fail open shown)
```

| Exception | Meaning |
| --- | --- |
| `BackendUnavailableError` | Redis could not be reached. Parent of the other two. |
| `BackendBusyError` | The connection pool is exhausted. Treat as throttled. |
| `BackendRejectedError` | Redis refused the command, for example a wrong data type at the key. Check your setup. |

- Each decision is one atomic Lua script and uses Redis server time, so client clocks do not matter.
- Limiters with the same algorithm, limit and rate share state for the same key. Pass a different `key_prefix` to keep them apart.
- redis-py retries failed connections by default. Set short timeouts and fewer retries on the client if a call must fail fast.

## Bounding memory

In-memory limiters keep one small entry per key. If keys come from the public, set a bound:

```python
from limivault import AsyncTokenBucket
from limivault.storage import AsyncInMemoryStorage

storage = AsyncInMemoryStorage(max_keys=50_000, state_idle_seconds=600)
limiter = AsyncTokenBucket(capacity=10, refill_rate=1, storage=storage)
```

`max_keys` evicts the least recently used key, which resets that key's limit, so set it above your number of active clients. `state_idle_seconds` drops idle keys and is safe at or above the time a limit needs to recover fully.

## Algorithms

Each one is available in memory and on Redis, sync and async.

| Algorithm | Memory per key | Burst behavior | Accuracy | Tradeoff |
| --- | --- | --- | --- | --- |
| Fixed window | O(1) | Up to twice the limit across a window boundary | Exact within each aligned window | Simple; boundary bursts are possible |
| Token bucket | O(1) | Up to the configured capacity | Exact token accounting | Smooth refill; the Redis version stores one GCRA timestamp per key |
| Sliding window log | O(requests in window) | Up to the configured limit | Exact moving window | Memory grows with the number of requests in the window |
| Sliding window counter | O(1) | Approximately the configured limit | Weighted approximation near boundaries | Efficient, with boundary estimation error |
| Leaky bucket meter | O(1) | Up to the configured capacity | Exact continuous-volume accounting | Smooth capacity accounting |
| Leaky bucket queue | O(1) | Up to the configured capacity in whole requests | Exact discrete queue accounting | Drains whole request units |

## Metrics and logging

Pass `metrics=` any object with `on_allowed`, `on_denied` and `on_backend_error`. Events come from `allow()` decisions and are sent after the lock is released, so sort by `timestamp` if order matters. Hooks run inline: keep them fast.

Per-decision DEBUG logs are off by default. To see them:

```python
import logging
from limivault.logging import configure_logging

configure_logging(level=logging.DEBUG)
```

## Command line

```sh
limivault demo --algorithm fixed_window --param1 5 --param2 60 --requests 8
limivault lua-demo --algorithm fixed_window --param1 5 --param2 60 --redis-host localhost
```

`lua-demo` needs Redis. Start a local one with `docker compose -f docker-compose.redis.yml up -d`.

The benchmarks need a source checkout:

```sh
limivault benchmark -- --concurrency 1 10 100 --num-keys 1 100
limivault lua-benchmark -- --concurrency 1 10 100
limivault memory --n-keys 100 1000
```

They report throughput and p50/p95/p99 latency. No results are published here, because they depend on the machine and the Redis setup.

## Limitations

- **In-memory limits are per process.** With N workers, clients get up to N times the limit. A `MultiProcessStateWarning` is raised when this looks likely. It cannot see other containers. Use Redis to share a limit, or `InMemoryStorage(multiprocess_safe=True)` for processes on one machine, which is slower.
- **Every Redis decision costs a network round trip**, so it is much slower than in memory.
- **The sliding window log stores every admitted request in the window.** On Redis it also reads them all on each call, which blocks the server for that time. Use the sliding window counter for high limits.
- **`allow_wait()` is an estimate, not a reservation.** Another caller can take the capacity first, and waiting callers are not queued in order.
- **Checking two limits is two decisions.** If the first allows and the second denies, the first has already been charged.
- **Redis counters are only as durable as your Redis.** Losing its data resets limits, and a failover can lose the latest decisions. With a refill or leak rate of 0, a key also resets after one hour without calls, unless you set `ttl_seconds`.
- **Tested on a single Redis 7 server only.** Cluster, Sentinel and other versions are untested.

## Development

See [CONTRIBUTING.md](https://github.com/meghanag-16/rate-limiter/blob/main/CONTRIBUTING.md) for setup and checks. The Redis tests need Docker.
