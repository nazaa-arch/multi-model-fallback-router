"""Core multi-model fallback routing engine with retries, circuit breaking, and metrics."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .circuit_breaker import CircuitBreakerRegistry
from .config import ProviderConfig, RouterConfig
from .providers import (
    ChatRequest,
    ChatResponse,
    ProviderAdapter,
    ProviderError,
    TransportFn,
    create_adapter,
    urllib_transport,
)


@dataclass(frozen=True)
class RouteAttempt:
    provider: str
    kind: str
    model: str
    attempt_number: int
    status: str  # "success" | "failed" | "skipped_circuit_open"
    latency_ms: float
    status_code: int | None = None
    error: str | None = None
    rate_limited: bool = False


@dataclass(frozen=True)
class RouteResult:
    response: ChatResponse
    used_provider: str
    used_model: str
    fallback_used: bool
    attempts: tuple[RouteAttempt, ...]
    total_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "used_provider": self.used_provider,
            "used_model": self.used_model,
            "fallback_used": self.fallback_used,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "content": self.response.content,
            "usage": self.response.usage,
            "attempts": [
                {
                    "provider": a.provider,
                    "kind": a.kind,
                    "model": a.model,
                    "attempt_number": a.attempt_number,
                    "status": a.status,
                    "latency_ms": round(a.latency_ms, 2),
                    "status_code": a.status_code,
                    "error": a.error,
                    "rate_limited": a.rate_limited,
                }
                for a in self.attempts
            ],
        }


class AllProvidersFailedError(RuntimeError):
    """Raised when every enabled provider in the fallback chain failed or was tripped."""

    def __init__(self, attempts: tuple[RouteAttempt, ...]) -> None:
        self.attempts = attempts
        summary = "; ".join(
            f"{a.provider}#{a.attempt_number}: {a.error or a.status}" for a in attempts
        )
        super().__init__(f"All configured providers failed: {summary}")


@dataclass
class ProviderStats:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    circuit_skips: int = 0
    total_latency_ms: float = 0.0


class RouterMetrics:
    """Thread-safe metrics collector across providers."""

    def __init__(self, provider_names: list[str]) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_successes = 0
        self.total_failures = 0
        self.fallback_activations = 0
        self.providers: dict[str, ProviderStats] = {
            name: ProviderStats() for name in provider_names
        }

    def record_route_start(self) -> None:
        with self._lock:
            self.total_requests += 1

    def record_route_success(self, fallback_used: bool) -> None:
        with self._lock:
            self.total_successes += 1
            if fallback_used:
                self.fallback_activations += 1

    def record_route_failure(self) -> None:
        with self._lock:
            self.total_failures += 1

    def record_attempt(self, attempt: RouteAttempt) -> None:
        with self._lock:
            stats = self.providers.setdefault(attempt.provider, ProviderStats())
            if attempt.status == "skipped_circuit_open":
                stats.circuit_skips += 1
                return
            stats.requests += 1
            stats.total_latency_ms += attempt.latency_ms
            if attempt.status == "success":
                stats.successes += 1
            else:
                stats.failures += 1
                if attempt.rate_limited:
                    stats.rate_limits += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_requests": self.total_requests,
                "total_successes": self.total_successes,
                "total_failures": self.total_failures,
                "fallback_activations": self.fallback_activations,
                "providers": {
                    name: {
                        "requests": s.requests,
                        "successes": s.successes,
                        "failures": s.failures,
                        "rate_limits": s.rate_limits,
                        "circuit_skips": s.circuit_skips,
                        "avg_latency_ms": (
                            round(s.total_latency_ms / s.requests, 2) if s.requests else 0.0
                        ),
                    }
                    for name, s in self.providers.items()
                },
            }


class FallbackRouter:
    """Routes chat requests across ordered providers with retries and circuit breakers."""

    def __init__(
        self,
        config: RouterConfig,
        transport: TransportFn = urllib_transport,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._transport = transport
        self._clock = clock
        self._sleep = sleep_fn
        self._enabled_providers: tuple[ProviderConfig, ...] = tuple(
            p for p in config.providers if p.enabled
        )
        self._adapters: dict[str, ProviderAdapter] = {
            p.name: create_adapter(p) for p in self._enabled_providers
        }
        self._breakers = CircuitBreakerRegistry(config.circuit_breaker, clock=clock)
        for p in self._enabled_providers:
            self._breakers.get(p.name)
        self.metrics = RouterMetrics([p.name for p in self._enabled_providers])

    def route(self, request: ChatRequest) -> RouteResult:
        """Execute a request against enabled providers in priority order until one succeeds."""
        start_time = self._clock()
        self.metrics.record_route_start()
        attempts: list[RouteAttempt] = []
        primary_name = self._enabled_providers[0].name

        for provider in self._enabled_providers:
            breaker = self._breakers.get(provider.name)
            if not breaker.allow_request():
                skip_attempt = RouteAttempt(
                    provider=provider.name,
                    kind=provider.kind,
                    model=provider.model,
                    attempt_number=0,
                    status="skipped_circuit_open",
                    latency_ms=0.0,
                    error="Circuit breaker is OPEN",
                )
                attempts.append(skip_attempt)
                self.metrics.record_attempt(skip_attempt)
                continue

            adapter = self._adapters[provider.name]
            max_attempts = 1 + self.config.retry.max_retries

            for attempt_idx in range(1, max_attempts + 1):
                attempt_start = self._clock()
                try:
                    response = adapter.invoke(
                        request=request,
                        transport=self._transport,
                        retry_statuses=self.config.retry.retry_on_status,
                    )
                    latency_ms = max(0.0, (self._clock() - attempt_start) * 1000.0)
                    breaker.record_success()
                    ok_attempt = RouteAttempt(
                        provider=provider.name,
                        kind=provider.kind,
                        model=response.model,
                        attempt_number=attempt_idx,
                        status="success",
                        latency_ms=latency_ms,
                        status_code=200,
                    )
                    attempts.append(ok_attempt)
                    self.metrics.record_attempt(ok_attempt)

                    fallback_used = provider.name != primary_name
                    self.metrics.record_route_success(fallback_used=fallback_used)
                    total_latency_ms = max(0.0, (self._clock() - start_time) * 1000.0)
                    return RouteResult(
                        response=response,
                        used_provider=provider.name,
                        used_model=response.model,
                        fallback_used=fallback_used,
                        attempts=tuple(attempts),
                        total_latency_ms=total_latency_ms,
                    )
                except ProviderError as exc:
                    latency_ms = max(0.0, (self._clock() - attempt_start) * 1000.0)
                    fail_attempt = RouteAttempt(
                        provider=provider.name,
                        kind=provider.kind,
                        model=provider.model,
                        attempt_number=attempt_idx,
                        status="failed",
                        latency_ms=latency_ms,
                        status_code=exc.status_code,
                        error=str(exc),
                        rate_limited=exc.is_rate_limit,
                    )
                    attempts.append(fail_attempt)
                    self.metrics.record_attempt(fail_attempt)

                    if exc.retryable or exc.is_rate_limit:
                        breaker.record_failure(retry_after_seconds=exc.retry_after)

                    should_retry = (
                        exc.retryable
                        and attempt_idx < max_attempts
                        and breaker.state.value != "open"
                    )
                    if should_retry:
                        delay_s = self._compute_backoff_seconds(attempt_idx, exc.retry_after)
                        if delay_s > 0:
                            self._sleep(delay_s)
                        continue
                    break

        self.metrics.record_route_failure()
        raise AllProvidersFailedError(tuple(attempts))

    def _compute_backoff_seconds(self, attempt_idx: int, retry_after: float | None) -> float:
        base = self.config.retry.base_delay_ms / 1000.0
        max_delay = self.config.retry.max_delay_ms / 1000.0
        delay = min(max_delay, base * (self.config.retry.backoff_multiplier ** (attempt_idx - 1)))
        if retry_after is not None and retry_after > 0:
            delay = min(max_delay, max(delay, retry_after))
        return delay

    def health_status(self) -> dict[str, Any]:
        """Return current provider priority chain and circuit breaker states."""
        snapshots = self._breakers.snapshots()
        return {
            "router": self.config.name,
            "providers": [
                {
                    "name": p.name,
                    "kind": p.kind,
                    "model": p.model,
                    "priority": p.priority,
                    "enabled": p.enabled,
                    "endpoint": p.endpoint,
                    "circuit_state": snapshots[p.name].state.value,
                    "consecutive_failures": snapshots[p.name].consecutive_failures,
                    "open_until_remaining_s": snapshots[p.name].open_until_remaining_s,
                    "total_trips": snapshots[p.name].total_trips,
                }
                for p in self.config.providers
            ],
            "metrics": self.metrics.snapshot(),
        }
