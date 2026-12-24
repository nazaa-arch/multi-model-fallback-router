"""Async multi-model fallback router & Python SDK with persistent httpx connection pooling."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Awaitable, Callable

from .circuit_breaker import CircuitBreakerRegistry
from .config import ProviderConfig, RouterConfig, RoutingStrategy
from .finops import render_prometheus_metrics
from .providers import (
    AsyncTransportFn,
    ChatMessage,
    ChatRequest,
    ProviderAdapter,
    ProviderError,
    SimulatedTransport,
    TransportResponse,
    calculate_usage_cost_usd,
    create_adapter,
)
from .router import (
    AllProvidersFailedError,
    BudgetExceededError,
    RouteAttempt,
    RouteResult,
    RouterMetrics,
    compute_backoff_with_jitter,
    select_candidate_providers,
)


class HttpxPooledTransport:
    """Persistent httpx.AsyncClient connection-pooled HTTP transport."""

    def __init__(
        self,
        max_connections: int = 100,
        max_keepalive_connections: int = 20,
        keepalive_expiry: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self._external_client = client is not None
        self._client = client
        self._max_connections = max_connections
        self._max_keepalive_connections = max_keepalive_connections
        self._keepalive_expiry = keepalive_expiry

    def _ensure_client(self) -> Any:
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "httpx is required for HttpxPooledTransport. "
                    "Install with `pip install httpx` or `pip install -e '.[async]'`."
                ) from exc
            limits = httpx.Limits(
                max_connections=self._max_connections,
                max_keepalive_connections=self._max_keepalive_connections,
                keepalive_expiry=self._keepalive_expiry,
            )
            self._client = httpx.AsyncClient(limits=limits)
        return self._client

    @property
    def is_closed(self) -> bool:
        return self._client is None or bool(getattr(self._client, "is_closed", False))

    async def __call__(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> TransportResponse:
        import httpx

        client = self._ensure_client()
        try:
            resp = await client.post(url, headers=headers, content=body, timeout=timeout)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status_code, resp_headers, resp.content
        except httpx.TimeoutException as exc:
            raise TimeoutError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise ConnectionError(f"HTTP transport error contacting {url}: {exc}") from exc

    async def aclose(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None


class SimulatedAsyncTransport:
    """Async wrapper around SimulatedTransport for offline testing & chaos simulations."""

    def __init__(
        self,
        fail_providers: set[str] | None = None,
        latency_ms_by_provider: dict[str, float] | None = None,
    ) -> None:
        self._inner = SimulatedTransport(fail_providers=fail_providers)
        self.latency_ms_by_provider = dict(latency_ms_by_provider or {})

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._inner.calls

    async def __call__(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> TransportResponse:
        for key, delay_ms in self.latency_ms_by_provider.items():
            if key in url.lower():
                await asyncio.sleep(delay_ms / 1000.0)
                break
        return self._inner(url, headers, body, timeout)


class AsyncFallbackRouter:
    """Async multi-provider router with persistent connection pooling, circuit breakers, EWMA, and FinOps."""

    def __init__(
        self,
        config: RouterConfig,
        transport: AsyncTransportFn | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.config = config
        self._owned_transport = transport is None
        self._transport: AsyncTransportFn = (
            transport if transport is not None else HttpxPooledTransport()
        )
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

    async def __aenter__(self) -> "AsyncFallbackRouter":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owned_transport and hasattr(self._transport, "aclose"):
            await self._transport.aclose()  # type: ignore[union-attr]

    async def route(self, request: ChatRequest) -> RouteResult:
        """Asynchronously execute a chat request with policy-driven routing and failover."""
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
                    response = await adapter.invoke_async(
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
                        delay_s = compute_backoff_with_jitter(
                            self.config.retry, attempt_idx, exc.retry_after, rng=self._rng
                        )
                        if delay_s > 0:
                            await self._sleep(delay_s)
                        continue
                    break

        self.metrics.record_route_failure()
        raise AllProvidersFailedError(tuple(attempts))

    def models_list(self) -> dict[str, Any]:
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
        return render_prometheus_metrics(self.health_status())


class AsyncRouterClient:
    """Ergonomic async Python SDK client wrapping AsyncFallbackRouter."""

    def __init__(
        self,
        config: RouterConfig,
        transport: AsyncTransportFn | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.router = AsyncFallbackRouter(
            config=config,
            transport=transport,
            clock=clock,
            sleep_fn=sleep_fn,
            rng=rng,
        )

    async def __aenter__(self) -> "AsyncRouterClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self.router.aclose()

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        role: str | None = None,
        feature: str | None = None,
        strategy: str | None = None,
        max_cost_usd: float | None = None,
    ) -> RouteResult:
        req = ChatRequest.from_prompt(
            prompt=prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            role=role,
            feature=feature,
            strategy=strategy,
            max_cost_usd=max_cost_usd,
        )
        return await self.router.route(req)

    async def chat(
        self,
        messages: list[dict[str, str]] | tuple[ChatMessage, ...],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        role: str | None = None,
        feature: str | None = None,
        strategy: str | None = None,
        max_cost_usd: float | None = None,
    ) -> RouteResult:
        parsed_messages = tuple(
            m if isinstance(m, ChatMessage) else ChatMessage(role=m["role"], content=m["content"])
            for m in messages
        )
        req = ChatRequest(
            messages=parsed_messages,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            role=role,
            feature=feature,
            strategy=strategy,
            max_cost_usd=max_cost_usd,
        )
        return await self.router.route(req)

    def status(self) -> dict[str, Any]:
        return self.router.health_status()

    def models(self) -> dict[str, Any]:
        return self.router.models_list()

    def finops_report(self) -> dict[str, Any]:
        return self.router.metrics.finops.snapshot()

    def prometheus_metrics(self) -> str:
        return self.router.prometheus_metrics()
