"""Core multi-model fallback routing engine with retries, circuit breaking, EWMA latency, and FinOps."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from .circuit_breaker import CircuitBreakerRegistry
from .config import ProviderConfig, RouterConfig, RoutingStrategy
from .finops import FinOpsLedger, render_prometheus_metrics
from .providers import (
    ChatRequest,
    ChatResponse,
    ProviderAdapter,
    ProviderError,
    TransportFn,
    calculate_usage_cost_usd,
    create_adapter,
    estimate_request_cost_usd,
    urllib_transport,
)


@dataclass(frozen=True)
class RouteAttempt:
    provider: str
    kind: str
    model: str
    attempt_number: int
    status: str  # "success" | "failed" | "skipped_circuit_open" | "skipped_budget"
    latency_ms: float
    status_code: int | None = None
    error: str | None = None
    rate_limited: bool = False
    cost_usd: float = 0.0


@dataclass(frozen=True)
class RouteResult:
    response: ChatResponse
    used_provider: str
    used_model: str
    fallback_used: bool
    attempts: tuple[RouteAttempt, ...]
    total_latency_ms: float
    strategy_used: str = "priority"
    cost_usd: float = 0.0
    role: str = "default"
    feature: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "used_provider": self.used_provider,
            "used_model": self.used_model,
            "fallback_used": self.fallback_used,
            "strategy_used": self.strategy_used,
            "role": self.role,
            "feature": self.feature,
            "cost_usd": round(self.cost_usd, 8),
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
                    "cost_usd": round(a.cost_usd, 8),
                }
                for a in self.attempts
            ],
        }


class AllProvidersFailedError(RuntimeError):
    """Raised when every enabled provider in the fallback chain failed or was skipped."""

    def __init__(self, attempts: tuple[RouteAttempt, ...]) -> None:
        self.attempts = attempts
        summary = "; ".join(
            f"{a.provider}#{a.attempt_number}: {a.error or a.status}" for a in attempts
        )
        super().__init__(f"All configured providers failed: {summary}")


class BudgetExceededError(AllProvidersFailedError):
    """Raised when no provider fits within the active USD budget cap."""


@dataclass
class ProviderStats:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    circuit_skips: int = 0
    budget_skips: int = 0
    total_latency_ms: float = 0.0
    ewma_latency_ms: float = 0.0
    has_latency_sample: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0


class RouterMetrics:
    """Thread-safe metrics, EWMA latency, and FinOps collector across providers."""

    def __init__(
        self,
        providers: tuple[ProviderConfig, ...] | list[str],
        ewma_alpha: float = 0.3,
        budgets: dict[str, float] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.ewma_alpha = ewma_alpha
        self.total_requests = 0
        self.total_successes = 0
        self.total_failures = 0
        self.fallback_activations = 0
        self.finops = FinOpsLedger(budgets=budgets)
        self.providers: dict[str, ProviderStats] = {}
        for item in providers:
            if isinstance(item, ProviderConfig):
                self.providers[item.name] = ProviderStats(ewma_latency_ms=item.initial_latency_ms)
            else:
                self.providers[str(item)] = ProviderStats()

    def record_route_start(self) -> None:
        with self._lock:
            self.total_requests += 1

    def record_route_success(
        self,
        fallback_used: bool,
        provider: str | None = None,
        role: str = "default",
        feature: str = "default",
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with self._lock:
            self.total_successes += 1
            if fallback_used:
                self.fallback_activations += 1
            if provider is not None:
                stats = self.providers.setdefault(provider, ProviderStats())
                stats.input_tokens += max(0, int(input_tokens))
                stats.output_tokens += max(0, int(output_tokens))
                stats.total_cost_usd += max(0.0, float(cost_usd))
        if provider is not None:
            self.finops.record(
                provider=provider,
                role=role,
                feature=feature,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
            )

    def record_route_failure(self) -> None:
        with self._lock:
            self.total_failures += 1

    def record_attempt(self, attempt: RouteAttempt) -> None:
        with self._lock:
            stats = self.providers.setdefault(attempt.provider, ProviderStats())
            if attempt.status == "skipped_circuit_open":
                stats.circuit_skips += 1
                return
            if attempt.status == "skipped_budget":
                stats.budget_skips += 1
                return
            stats.requests += 1
            stats.total_latency_ms += attempt.latency_ms
            if attempt.status == "success":
                stats.successes += 1
                if not stats.has_latency_sample:
                    stats.ewma_latency_ms = attempt.latency_ms
                    stats.has_latency_sample = True
                else:
                    stats.ewma_latency_ms = (
                        self.ewma_alpha * attempt.latency_ms
                        + (1.0 - self.ewma_alpha) * stats.ewma_latency_ms
                    )
            else:
                stats.failures += 1
                if attempt.rate_limited:
                    stats.rate_limits += 1

    def get_ewma_latency_ms(self, provider_name: str, default: float = 250.0) -> float:
        with self._lock:
            stats = self.providers.get(provider_name)
            if stats is None:
                return default
            return stats.ewma_latency_ms

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            providers_snap = {
                name: {
                    "requests": s.requests,
                    "successes": s.successes,
                    "failures": s.failures,
                    "rate_limits": s.rate_limits,
                    "circuit_skips": s.circuit_skips,
                    "budget_skips": s.budget_skips,
                    "avg_latency_ms": (
                        round(s.total_latency_ms / s.requests, 2) if s.requests else 0.0
                    ),
                    "ewma_latency_ms": round(s.ewma_latency_ms, 2),
                    "input_tokens": s.input_tokens,
                    "output_tokens": s.output_tokens,
                    "total_cost_usd": round(s.total_cost_usd, 8),
                }
                for name, s in self.providers.items()
            }
            return {
                "total_requests": self.total_requests,
                "total_successes": self.total_successes,
                "total_failures": self.total_failures,
                "fallback_activations": self.fallback_activations,
                "providers": providers_snap,
                "finops": self.finops.snapshot(),
            }


def compute_backoff_with_jitter(
    retry_policy: Any,
    attempt_idx: int,
    retry_after: float | None,
    rng: Callable[[], float] = random.random,
) -> float:
    """Compute exponential backoff delay in seconds with symmetric jitter and Retry-After respect."""
    base = retry_policy.base_delay_ms / 1000.0
    max_delay = retry_policy.max_delay_ms / 1000.0
    raw_delay = min(max_delay, base * (retry_policy.backoff_multiplier ** (attempt_idx - 1)))

    jitter_ratio = getattr(retry_policy, "jitter_ratio", 0.0)
    if jitter_ratio > 0.0 and raw_delay > 0.0:
        # Uniform jitter in [1 - jitter_ratio, 1 + jitter_ratio], clamped to [0, max_delay]
        factor = (1.0 - jitter_ratio) + (2.0 * jitter_ratio * rng())
        delay = min(max_delay, max(0.0, raw_delay * factor))
    else:
        delay = raw_delay

    if retry_after is not None and retry_after > 0:
        delay = min(max_delay, max(delay, retry_after))
    return delay


def select_candidate_providers(
    enabled_providers: tuple[ProviderConfig, ...],
    strategy: RoutingStrategy,
    request: ChatRequest,
    metrics: RouterMetrics,
) -> tuple[list[ProviderConfig], list[RouteAttempt]]:
    """Order enabled providers by routing strategy and enforce budget caps when active."""
    skipped: list[RouteAttempt] = []
    candidates = list(enabled_providers)

    if strategy == RoutingStrategy.PRIORITY:
        candidates.sort(key=lambda p: p.priority)
        return candidates, skipped

    if strategy == RoutingStrategy.LOWEST_COST:
        candidates.sort(key=lambda p: (estimate_request_cost_usd(p, request), p.priority))
        return candidates, skipped

    if strategy == RoutingStrategy.LOWEST_LATENCY:
        candidates.sort(
            key=lambda p: (
                metrics.get_ewma_latency_ms(p.name, default=p.initial_latency_ms),
                p.priority,
            )
        )
        return candidates, skipped

    if strategy == RoutingStrategy.BUDGET_CAPPED:
        role = request.resolved_role
        feature = request.resolved_feature
        ledger_remaining = metrics.finops.remaining_budget(role=role, feature=feature)
        caps = [c for c in (request.max_cost_usd, ledger_remaining) if c is not None]
        effective_cap = min(caps) if caps else None

        eligible: list[ProviderConfig] = []
        for p in sorted(candidates, key=lambda item: (estimate_request_cost_usd(item, request), item.priority)):
            est_cost = estimate_request_cost_usd(p, request)
            if effective_cap is not None and est_cost > effective_cap + 1e-12:
                skipped.append(
                    RouteAttempt(
                        provider=p.name,
                        kind=p.kind,
                        model=p.model,
                        attempt_number=0,
                        status="skipped_budget",
                        latency_ms=0.0,
                        error=(
                            f"Estimated cost ${est_cost:.6f} exceeds remaining budget "
                            f"${effective_cap:.6f}"
                        ),
                    )
                )
            else:
                eligible.append(p)
        return eligible, skipped

    candidates.sort(key=lambda p: p.priority)
    return candidates, skipped


class FallbackRouter:
    """Routes chat requests across providers with policies, jittered retries, circuit breakers, and FinOps."""

    def __init__(
        self,
        config: RouterConfig,
        transport: TransportFn = urllib_transport,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.config = config
        self._transport = transport
        self._clock = clock
        self._sleep = sleep_fn
        self._rng = rng
        self._enabled_providers: tuple[ProviderConfig, ...] = tuple(
            p for p in config.providers if p.enabled
        )
        self._adapters: dict[str, ProviderAdapter] = {
            p.name: create_adapter(p) for p in self._enabled_providers
        }
        self._breakers = CircuitBreakerRegistry(config.circuit_breaker, clock=clock)
        for p in self._enabled_providers:
            self._breakers.get(p.name)
        self.metrics = RouterMetrics(
            self._enabled_providers,
            ewma_alpha=config.ewma_alpha,
            budgets=config.budgets,
        )

    def route(self, request: ChatRequest) -> RouteResult:
        """Execute a request against enabled providers according to the active routing strategy."""
        start_time = self._clock()
        self.metrics.record_route_start()
        strategy = (
            RoutingStrategy.parse(request.strategy)
            if request.strategy is not None
            else self.config.strategy
        )
        role = request.resolved_role
        feature = request.resolved_feature

        candidates, budget_skips = select_candidate_providers(
            self._enabled_providers, strategy, request, self.metrics
        )
        attempts: list[RouteAttempt] = list(budget_skips)
        for skip in budget_skips:
            self.metrics.record_attempt(skip)

        if not candidates:
            self.metrics.record_route_failure()
            raise BudgetExceededError(tuple(attempts))

        primary_name = candidates[0].name

        for provider in candidates:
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
                    cost_usd = calculate_usage_cost_usd(provider, response.usage)
                    breaker.record_success()
                    ok_attempt = RouteAttempt(
                        provider=provider.name,
                        kind=provider.kind,
                        model=response.model,
                        attempt_number=attempt_idx,
                        status="success",
                        latency_ms=latency_ms,
                        status_code=200,
                        cost_usd=cost_usd,
                    )
                    attempts.append(ok_attempt)
                    self.metrics.record_attempt(ok_attempt)

                    fallback_used = provider.name != primary_name
                    self.metrics.record_route_success(
                        fallback_used=fallback_used,
                        provider=provider.name,
                        role=role,
                        feature=feature,
                        input_tokens=response.usage.get("input_tokens", 0),
                        output_tokens=response.usage.get("output_tokens", 0),
                        cost_usd=cost_usd,
                    )
                    total_latency_ms = max(0.0, (self._clock() - start_time) * 1000.0)
                    return RouteResult(
                        response=response,
                        used_provider=provider.name,
                        used_model=response.model,
                        fallback_used=fallback_used,
                        attempts=tuple(attempts),
                        total_latency_ms=total_latency_ms,
                        strategy_used=strategy.value,
                        cost_usd=cost_usd,
                        role=role,
                        feature=feature,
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
        return compute_backoff_with_jitter(
            self.config.retry, attempt_idx, retry_after, rng=self._rng
        )

    def models_list(self) -> dict[str, Any]:
        """Return OpenAI-compatible /v1/models listing."""
        snapshots = self._breakers.snapshots()
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": p.model,
                    "object": "model",
                    "created": now,
                    "owned_by": p.kind,
                    "provider": p.name,
                    "priority": p.priority,
                    "enabled": p.enabled,
                    "circuit_state": (
                        snapshots[p.name].state.value if p.name in snapshots else "disabled"
                    ),
                    "pricing_per_1m_tokens_usd": {
                        "input": p.cost_per_1m_input_tokens,
                        "output": p.cost_per_1m_output_tokens,
                    },
                }
                for p in self.config.providers
                if p.enabled
            ],
        }

    def health_status(self) -> dict[str, Any]:
        """Return current provider priority chain, circuit breaker states, EWMA latency, and FinOps."""
        snapshots = self._breakers.snapshots()
        metrics_snap = self.metrics.snapshot()
        return {
            "status": "ok",
            "router": self.config.name,
            "strategy": self.config.strategy.value,
            "providers": [
                {
                    "name": p.name,
                    "kind": p.kind,
                    "model": p.model,
                    "priority": p.priority,
                    "enabled": p.enabled,
                    "endpoint": p.endpoint,
                    "cost_per_1m_input_tokens": p.cost_per_1m_input_tokens,
                    "cost_per_1m_output_tokens": p.cost_per_1m_output_tokens,
                    "circuit_state": (
                        snapshots[p.name].state.value if p.name in snapshots else "disabled"
                    ),
                    "consecutive_failures": (
                        snapshots[p.name].consecutive_failures if p.name in snapshots else 0
                    ),
                    "failure_rate": (
                        snapshots[p.name].failure_rate if p.name in snapshots else 0.0
                    ),
                    "window_samples": (
                        snapshots[p.name].window_samples if p.name in snapshots else 0
                    ),
                    "open_until_remaining_s": (
                        snapshots[p.name].open_until_remaining_s if p.name in snapshots else 0.0
                    ),
                    "total_trips": snapshots[p.name].total_trips if p.name in snapshots else 0,
                    "ewma_latency_ms": (
                        (metrics_snap["providers"].get(p.name) or {}).get("ewma_latency_ms", 0.0)
                    ),
                }
                for p in self.config.providers
            ],
            "metrics": metrics_snap,
            "finops": metrics_snap["finops"],
        }

    def prometheus_metrics(self) -> str:
        """Render Prometheus exposition text for /metrics scraping."""
        return render_prometheus_metrics(self.health_status())
