# Changelog

## 0.1.2 - Unreleased

### Added
- `BackendBusyError` (subclass of `BackendUnavailableError`) raised by every Redis limiter when the redis-py connection pool is exhausted (`MaxConnectionsError`, or a `BlockingConnectionPool` timeout). `BackendErrorEvent` gains `kind` (`"busy"` / `"unavailable"`). Prevents apps that fail open on outages from admitting whole bursts unchecked while Redis is healthy.
- `MultiProcessStateWarning`, emitted once per process when in-memory storage appears to run in one of several workers. Silence with `LIMIVAULT_SILENCE_MULTIPROCESS_WARNING=1`.
- `max_keys` and `state_idle_seconds` options on `InMemoryStorage` / `AsyncInMemoryStorage` to bound per-key state and locks; `len(storage)` and `storage.evicted_count`.
- `BackendRejectedError` (subclass of `BackendUnavailableError`, `kind="rejected"`) for commands that Redis refuses, such as `WRONGTYPE`.
- Support for Python 3.12 and 3.13.

### Changed
- Redis key names now include the limit and the period or rate, so two limits on the same user no longer overwrite each other. Counters start fresh once when upgrading, and when you change a limit.
- The in-memory sliding window log no longer rescans the window on every call.
- In-memory limiters wrap their clock so it never goes backwards. A backwards jump now freezes time instead of granting a fresh quota (fixed window and sliding window counter previously over-admitted).
- The `allow()` contract and README now state that Redis limiters raise `BackendUnavailableError` / `BackendBusyError`; "never raises" applies to bad input only. The README Redis example uses a `BlockingConnectionPool` and shows the error handling.

### Fixed
- Sliding window counter (all four classes): fractional periods such as `0.1` could drop the previous window's count because of float rounding, and admit up to twice the limit.
- Redis fixed window and sliding window counter: a backwards step of the Redis server clock no longer grants a fresh quota. The Redis leaky bucket meter no longer leaks the same time twice after such a step.
- Redis limiters no longer call Redis a second time after a failure just to timestamp the error event. During an outage `allow()` now fails in about half the time. The event timestamp comes from the local clock.
- Redis metrics timestamps keep their fraction (they were cut to whole seconds).
- Redis command errors such as `WRONGTYPE` no longer look like an outage.
- A lock removed by the idle sweep just before a caller acquired it can no longer let two callers into the same key at once.
- Leaky bucket queue (all four classes): after an idle period, two requests could pass back to back. The drain schedule now restarts when the queue is empty.
- Corrected outdated notes on clocks and logging.

### Tests
- Replaced repeated validation tests with one contract test over all 24 classes, removed trivial cases, and added tests for silent failures (idle time building up quota, lost drain time, inexact waits).

## 0.1.1 - 2026-10-08

- Fixed README badges and links so they display correctly on PyPI.

## 0.1.0 - 2026-10-07

### Added
- End-to-end checks for the public API, CLI, backend parity, and simulation-to-CSV flows.
- Multi-job GitHub Actions for Linux, Windows, Redis containers, and wheel installs.
- Package classifiers and a documented known-limitations section in the README.

### Changed
- Root imports lazily expose algorithms, exceptions, metrics, ergonomics, and simulation APIs.
- Redis-backed rate limiting uses direct Lua algorithms alongside in-memory implementations.

### Fixed
- Normalised mixed CRLF/LF line endings and ignored parallel coverage data files.

### Removed
- The lock-backed Redis storage implementation and its dedicated tests.
