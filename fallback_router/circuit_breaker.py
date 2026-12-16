"""Thread-safe circuit breaker state machine for provider failover."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .config import CircuitBreakerConfig


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class CircuitSnapshot:
    provider: str
    state: CircuitState
    consecutive_failures: int
    open_until_remaining_s: float
    total_trips: int


class CircuitBreaker:
    """Tracks consecutive failures and isolates unhealthy providers."""

    def __init__(
        self,
        provider_name: str,
        config: CircuitBreakerConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider_name = provider_name
        self._config = config
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_until = 0.0
        self._half_open_in_flight = 0
        self._total_trips = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._refresh_state_locked(self._clock())
            return self._state

    def _refresh_state_locked(self, now: float) -> None:
        if self._state == CircuitState.OPEN and now >= self._opened_until:
            self._state = CircuitState.HALF_OPEN
            self._half_open_in_flight = 0

    def allow_request(self) -> bool:
        """Return True if a request is permitted to hit this provider."""
        with self._lock:
            now = self._clock()
            self._refresh_state_locked(now)
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.OPEN:
                return False
            # HALF_OPEN: allow bounded probe calls
            if self._half_open_in_flight < self._config.half_open_max_calls:
                self._half_open_in_flight += 1
                return True
            return False

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._opened_until = 0.0
            self._half_open_in_flight = 0

    def record_failure(self, retry_after_seconds: float | None = None) -> None:
        """Record a failure and open the circuit if threshold is reached."""
        with self._lock:
            now = self._clock()
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._trip_locked(now, retry_after_seconds)
                return

            self._consecutive_failures += 1
            if (
                self._consecutive_failures >= self._config.failure_threshold
                or (retry_after_seconds is not None and retry_after_seconds > 0)
            ):
                self._trip_locked(now, retry_after_seconds)

    def _trip_locked(self, now: float, retry_after_seconds: float | None) -> None:
        cooldown = self._config.cooldown_seconds
        if retry_after_seconds is not None and retry_after_seconds > cooldown:
            cooldown = retry_after_seconds
        self._state = CircuitState.OPEN
        self._opened_until = now + cooldown
        self._total_trips += 1

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._opened_until = 0.0
            self._half_open_in_flight = 0

    def snapshot(self) -> CircuitSnapshot:
        with self._lock:
            now = self._clock()
            self._refresh_state_locked(now)
            remaining = (
                max(0.0, self._opened_until - now)
                if self._state == CircuitState.OPEN
                else 0.0
            )
            return CircuitSnapshot(
                provider=self.provider_name,
                state=self._state,
                consecutive_failures=self._consecutive_failures,
                open_until_remaining_s=round(remaining, 3),
                total_trips=self._total_trips,
            )


class CircuitBreakerRegistry:
    """Manages per-provider CircuitBreaker instances."""

    def __init__(
        self,
        config: CircuitBreakerConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()

    def get(self, provider_name: str) -> CircuitBreaker:
        with self._lock:
            if provider_name not in self._breakers:
                self._breakers[provider_name] = CircuitBreaker(
                    provider_name=provider_name,
                    config=self._config,
                    clock=self._clock,
                )
            return self._breakers[provider_name]

    def snapshots(self) -> dict[str, CircuitSnapshot]:
        with self._lock:
            names = list(self._breakers.keys())
        return {name: self.get(name).snapshot() for name in names}
