"""Unit and chaos tests for failure-rate circuit breakers, jittered backoff, routing policies, and FinOps."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from fallback_router import (
    BudgetExceededError,
    ChatRequest,
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
    FallbackRouter,
    RoutingStrategy,
    SimulatedTransport,
    load_config,
    load_config_from_dict,
)


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _multi_provider_config(
    strategy: str = "priority",
    max_retries: int = 1,
    failure_threshold: int = 3,
    budgets: dict[str, float] | None = None,
    include_mock: bool = True,
) -> dict:
    providers = [
        {
            "name": "deepseek-primary",
            "kind": "deepseek",
            "priority": 1,
            "model": "deepseek-chat",
            "endpoint": "https://api.deepseek.com/v1/chat/completions",
            "api_key": "test-ds",
            "cost_per_1m_input_tokens": 0.14,
            "cost_per_1m_output_tokens": 0.28,
            "initial_latency_ms": 300.0,
        },
        {
            "name": "gemini-flash",
            "kind": "gemini",
            "priority": 2,
            "model": "gemini-2.5-flash",
            "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            "api_key": "test-gem",
            "cost_per_1m_input_tokens": 0.15,
            "cost_per_1m_output_tokens": 0.60,
            "initial_latency_ms": 220.0,
        },
        {
            "name": "openrouter-pool",
            "kind": "openrouter",
            "priority": 3,
            "model": "openai/gpt-4o-mini",
            "endpoint": "https://openrouter.ai/api/v1/chat/completions",
            "api_key": "test-or",
            "cost_per_1m_input_tokens": 0.20,
            "cost_per_1m_output_tokens": 0.80,
            "initial_latency_ms": 350.0,
        },
        {
            "name": "openai-premium",
            "kind": "openai",
            "priority": 4,
            "model": "gpt-4o",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "api_key": "test-oai",
            "cost_per_1m_input_tokens": 2.50,
            "cost_per_1m_output_tokens": 10.00,
            "initial_latency_ms": 280.0,
        },
        {
            "name": "ollama-local",
            "kind": "ollama",
            "priority": 5,
            "model": "llama3.2",
            "endpoint": "http://127.0.0.1:11434/v1/chat/completions",
            "cost_per_1m_input_tokens": 0.0,
            "cost_per_1m_output_tokens": 0.0,
            "initial_latency_ms": 400.0,
        },
    ]
    if include_mock:
        providers.append(
            {
                "name": "offline-mock",
                "kind": "mock",
                "priority": 6,
                "model": "deterministic-mock-v1",
                "cost_per_1m_input_tokens": 0.0,
                "cost_per_1m_output_tokens": 0.0,
                "initial_latency_ms": 10.0,
            }
        )

    return {
        "router": {
            "name": "chaos-test-router",
            "strategy": strategy,
            "ewma_alpha": 0.5,
            "budgets": budgets or {},
        },
        "retry": {
            "max_retries": max_retries,
            "base_delay_ms": 100,
            "max_delay_ms": 1000,
            "backoff_multiplier": 2.0,
            "jitter_ratio": 0.25,
            "retry_on_status": [429, 500, 502, 503, 504],
        },
        "circuit_breaker": {
            "failure_threshold": failure_threshold,
            "failure_rate_threshold": 0.5,
            "min_samples_for_rate": 4,
            "window_size": 10,
            "cooldown_seconds": 15.0,
            "half_open_max_calls": 2,
            "half_open_success_threshold": 2,
        },
        "providers": providers,
    }


class TestProductionCircuitBreaker(unittest.TestCase):
    def test_failure_rate_trips_without_hitting_consecutive_threshold(self) -> None:
        clock = FakeClock()
        cb = CircuitBreaker(
            provider_name="deepseek-primary",
            config=CircuitBreakerConfig(
                failure_threshold=5,
                failure_rate_threshold=0.5,
                min_samples_for_rate=4,
                window_size=6,
                cooldown_seconds=10.0,
                half_open_max_calls=2,
                half_open_success_threshold=2,
            ),
            clock=clock,
        )

        # Interleaved failures (never reaches 5 consecutive) -> 2/4 = 50% trips circuit
        cb.record_success()
        cb.record_failure()
        cb.record_success()
        self.assertEqual(cb.state, CircuitState.CLOSED)

        cb.record_failure()
        self.assertEqual(cb.state, CircuitState.OPEN)
        snap = cb.snapshot()
        self.assertEqual(snap.failure_rate, 0.5)
        self.assertEqual(snap.window_samples, 4)
        self.assertEqual(snap.total_trips, 1)

        # Cooldown expires -> HALF_OPEN requires 2 probe successes to close
        clock.advance(10.0)
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)
        self.assertTrue(cb.allow_request())
        self.assertTrue(cb.allow_request())
        self.assertFalse(cb.allow_request())  # probe budget (2) exhausted

        cb.record_success()
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)
        cb.record_success()
        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertEqual(cb.snapshot().failure_rate, 0.0)


class TestChaosFailoverAndJitter(unittest.TestCase):
    def test_full_cascade_429_503_timeout_500_502_falls_back_to_mock(self) -> None:
        cfg = load_config_from_dict(_multi_provider_config(max_retries=1, failure_threshold=2))
        call_log: list[str] = []

        def chaos_transport(url: str, headers: dict, body: bytes, timeout: float):
            call_log.append(url)
            if "deepseek.com" in url:
                return 429, {"retry-after": "1"}, json.dumps({"error": {"message": "429 limit"}}).encode()
            if "googleapis.com" in url:
                return 503, {}, json.dumps({"error": {"message": "503 unavailable"}}).encode()
            if "openrouter.ai" in url:
                raise TimeoutError("openrouter read timeout")
            if "api.openai.com" in url:
                return 500, {}, json.dumps({"error": {"message": "500 upstream error"}}).encode()
            return 502, {}, json.dumps({"error": {"message": "502 ollama down"}}).encode()

        sleeps: list[float] = []
        # Deterministic RNG sequence to verify jitter is applied
        rng_values = iter([0.0, 1.0, 0.5, 0.0, 1.0, 0.5])
        router = FallbackRouter(
            cfg,
            transport=chaos_transport,
            sleep_fn=sleeps.append,
            rng=lambda: next(rng_values, 0.5),
        )

        res = router.route(ChatRequest.from_prompt("Chaos resilience probe"))
        self.assertEqual(res.used_provider, "offline-mock")
        self.assertTrue(res.fallback_used)
        self.assertIn("[Mock:deterministic-mock-v1#", res.response.content)

        # Verify every tier was attempted before mock succeeded
        attempted_providers = {a.provider for a in res.attempts}
        self.assertEqual(
            attempted_providers,
            {
                "deepseek-primary",
                "gemini-flash",
                "openrouter-pool",
                "openai-premium",
                "ollama-local",
                "offline-mock",
            },
        )
        # Verify jittered backoff delays were recorded and bounded
        self.assertGreaterEqual(len(sleeps), 3)
        self.assertTrue(any(abs(d - 0.075) < 1e-6 for d in sleeps))  # 0.1 * (1 - 0.25)
        self.assertTrue(any(abs(d - 0.125) < 1e-6 for d in sleeps))  # 0.1 * (1 + 0.25)

    def test_production_yaml_loads_all_six_providers(self) -> None:
        prod_yaml = Path(__file__).resolve().parent.parent / "router.production.yaml"
        cfg = load_config(prod_yaml)
        self.assertEqual(cfg.strategy, RoutingStrategy.LOWEST_COST)
        self.assertEqual(len(cfg.providers), 6)
        self.assertEqual(
            [p.kind for p in cfg.providers],
            ["deepseek", "gemini", "openrouter", "openai", "ollama", "mock"],
        )


class TestRoutingPoliciesAndFinOps(unittest.TestCase):
    def test_lowest_cost_prefers_cheapest_provider(self) -> None:
        cfg = load_config_from_dict(
            _multi_provider_config(strategy="lowest-cost", include_mock=False)
        )
        # Paid providers only when ollama fails -> deepseek is cheapest ($0.14/$0.28 per 1M)
        router = FallbackRouter(
            cfg,
            transport=SimulatedTransport(fail_providers={"ollama"}),
            sleep_fn=lambda _: None,
        )
        res = router.route(ChatRequest.from_prompt("Optimize my SQL query"))
        self.assertEqual(res.used_provider, "deepseek-primary")
        self.assertEqual(res.strategy_used, "lowest-cost")
        self.assertGreater(res.cost_usd, 0.0)

    def test_lowest_latency_tracks_ewma_and_switches_to_faster_provider(self) -> None:
        clock = FakeClock(initial=100.0)
        cfg = load_config_from_dict(
            {
                "router": {"name": "ewma-router", "strategy": "priority", "ewma_alpha": 0.5},
                "providers": [
                    {
                        "name": "slow-primary",
                        "kind": "deepseek",
                        "priority": 1,
                        "model": "deepseek-chat",
                        "endpoint": "https://api.deepseek.com/v1/chat/completions",
                        "initial_latency_ms": 100.0,
                    },
                    {
                        "name": "fast-secondary",
                        "kind": "openai",
                        "priority": 2,
                        "model": "gpt-4o-mini",
                        "endpoint": "https://api.openai.com/v1/chat/completions",
                        "initial_latency_ms": 120.0,
                    },
                ],
            }
        )

        def timed_transport(url: str, headers: dict, body: bytes, timeout: float):
            if "deepseek.com" in url:
                clock.advance(0.600)  # 600ms slow
            else:
                clock.advance(0.030)  # 30ms fast
            return SimulatedTransport()(url, headers, body, timeout)

        router = FallbackRouter(cfg, transport=timed_transport, clock=clock, sleep_fn=lambda _: None)

        # Warm up slow-primary via priority strategy -> EWMA becomes 600ms
        r1 = router.route(ChatRequest.from_prompt("warm up"))
        self.assertEqual(r1.used_provider, "slow-primary")
        self.assertAlmostEqual(router.metrics.get_ewma_latency_ms("slow-primary"), 600.0, places=1)

        # Now request lowest-latency -> fast-secondary (initial 120ms < 600ms) is preferred and measures 30ms
        r2 = router.route(ChatRequest.from_prompt("fast path", strategy="lowest-latency"))
        self.assertEqual(r2.used_provider, "fast-secondary")
        self.assertAlmostEqual(router.metrics.get_ewma_latency_ms("fast-secondary"), 30.0, places=1)

    def test_budget_capped_skips_expensive_and_enforces_role_budget(self) -> None:
        cfg = load_config_from_dict(
            _multi_provider_config(
                strategy="budget-capped",
                budgets={"role:analyst": 0.000001},
                include_mock=True,
            )
        )
        router = FallbackRouter(cfg, transport=SimulatedTransport(), sleep_fn=lambda _: None)

        # Tight role budget ($0.000001) skips paid providers and routes to $0 free provider
        res = router.route(
            ChatRequest.from_prompt("Summarize report", role="analyst", feature="summarize")
        )
        self.assertIn(res.used_provider, {"ollama-local", "offline-mock"})
        self.assertEqual(res.cost_usd, 0.0)

        # Without any $0 provider, exceeding max_cost_usd raises BudgetExceededError
        paid_only_cfg = load_config_from_dict(
            {
                "router": {"name": "paid-only", "strategy": "budget-capped"},
                "providers": [
                    {
                        "name": "openai-premium",
                        "kind": "openai",
                        "priority": 1,
                        "model": "gpt-4o",
                        "endpoint": "https://api.openai.com/v1/chat/completions",
                        "cost_per_1m_input_tokens": 5.0,
                        "cost_per_1m_output_tokens": 15.0,
                    }
                ],
            }
        )
        paid_router = FallbackRouter(paid_only_cfg, transport=SimulatedTransport())
        with self.assertRaises(BudgetExceededError):
            paid_router.route(ChatRequest.from_prompt("Too expensive", max_cost_usd=0.0000001))

    def test_finops_per_role_and_per_feature_attribution(self) -> None:
        cfg = load_config_from_dict(_multi_provider_config(strategy="priority", include_mock=False))
        router = FallbackRouter(cfg, transport=SimulatedTransport(), sleep_fn=lambda _: None)

        r1 = router.route(ChatRequest.from_prompt("Plan sprint", role="planner", feature="roadmap"))
        r2 = router.route(ChatRequest.from_prompt("Write code", role="coder", feature="codegen"))
        r3 = router.route(ChatRequest.from_prompt("Review PR", role="coder", feature="review"))

        finops = router.metrics.finops.snapshot()
        self.assertEqual(finops["total"]["requests"], 3)
        self.assertEqual(finops["by_role"]["planner"]["requests"], 1)
        self.assertEqual(finops["by_role"]["coder"]["requests"], 2)
        self.assertEqual(finops["by_feature"]["roadmap"]["requests"], 1)
        self.assertEqual(finops["by_feature"]["codegen"]["requests"], 1)
        self.assertEqual(finops["by_feature"]["review"]["requests"], 1)
        self.assertAlmostEqual(
            finops["total"]["cost_usd"],
            round(r1.cost_usd + r2.cost_usd + r3.cost_usd, 8),
            places=8,
        )


if __name__ == "__main__":
    unittest.main()
