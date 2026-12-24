"""Async SDK (httpx connection pooling), deterministic mock, and FastAPI gateway integration tests."""

from __future__ import annotations

import unittest

import httpx

from fallback_router import (
    AsyncFallbackRouter,
    AsyncRouterClient,
    HttpxPooledTransport,
    SimulatedAsyncTransport,
    load_config_from_dict,
)
from fallback_router.fastapi_app import create_fastapi_app


def _async_fleet_config() -> dict:
    return {
        "router": {
            "name": "async-gateway-router",
            "strategy": "priority",
            "ewma_alpha": 0.4,
            "budgets": {"role:intern": 0.0000001},
        },
        "retry": {
            "max_retries": 1,
            "base_delay_ms": 10,
            "max_delay_ms": 50,
            "backoff_multiplier": 2.0,
            "jitter_ratio": 0.1,
            "retry_on_status": [429, 500, 502, 503, 504],
        },
        "circuit_breaker": {
            "failure_threshold": 2,
            "failure_rate_threshold": 0.5,
            "min_samples_for_rate": 4,
            "window_size": 10,
            "cooldown_seconds": 30.0,
            "half_open_max_calls": 1,
        },
        "providers": [
            {
                "name": "deepseek-primary",
                "kind": "deepseek",
                "priority": 1,
                "model": "deepseek-chat",
                "endpoint": "https://api.deepseek.com/v1/chat/completions",
                "api_key": "test-ds",
                "cost_per_1m_input_tokens": 0.14,
                "cost_per_1m_output_tokens": 0.28,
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
            },
            {
                "name": "offline-mock",
                "kind": "mock",
                "priority": 3,
                "model": "deterministic-mock-v1",
                "cost_per_1m_input_tokens": 0.0,
                "cost_per_1m_output_tokens": 0.0,
            },
        ],
    }


class TestAsyncSDKAndPooling(unittest.IsolatedAsyncioTestCase):
    async def test_httpx_pooled_transport_reuses_client_and_fails_over(self) -> None:
        seen_hosts: list[str] = []

        def mock_handler(request: httpx.Request) -> httpx.Response:
            seen_hosts.append(request.url.host)
            if request.url.host == "api.deepseek.com":
                return httpx.Response(
                    429,
                    headers={"Retry-After": "1"},
                    json={"error": {"message": "DeepSeek throttled"}},
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "Pooled Gemini OK"}]}}],
                    "usageMetadata": {"promptTokenCount": 25, "candidatesTokenCount": 10},
                },
            )

        pooled_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
        transport = HttpxPooledTransport(client=pooled_client)
        cfg = load_config_from_dict(_async_fleet_config())

        try:
            async with AsyncRouterClient(
                cfg, transport=transport, sleep_fn=_noop_sleep
            ) as client:
                r1 = await client.complete("Ping 1", role="coder", feature="autocomplete")
                r2 = await client.chat(
                    [{"role": "user", "content": "Ping 2"}],
                    role="coder",
                    feature="autocomplete",
                )

                self.assertEqual(r1.used_provider, "gemini-flash")
                self.assertTrue(r1.fallback_used)
                self.assertEqual(r1.response.content, "Pooled Gemini OK")
                # Second call skips deepseek because Retry-After tripped its circuit
                self.assertEqual(r2.attempts[0].status, "skipped_circuit_open")
                self.assertEqual(r2.used_provider, "gemini-flash")

                finops = client.finops_report()
                self.assertEqual(finops["by_role"]["coder"]["requests"], 2)
                self.assertEqual(finops["by_feature"]["autocomplete"]["input_tokens"], 50)
        finally:
            await pooled_client.aclose()

        self.assertEqual(seen_hosts, ["api.deepseek.com", "generativelanguage.googleapis.com", "generativelanguage.googleapis.com"])

    async def test_offline_deterministic_mock_zero_key(self) -> None:
        cfg = load_config_from_dict(
            {
                "router": {"name": "offline-only"},
                "providers": [
                    {
                        "name": "offline-mock",
                        "kind": "mock",
                        "model": "mock-zero-key",
                    }
                ],
            }
        )
        async with AsyncRouterClient(cfg) as client:
            r1 = await client.complete("Hello offline world")
            r2 = await client.complete("Hello offline world")
            self.assertEqual(r1.response.content, r2.response.content)
            self.assertEqual(r1.used_provider, "offline-mock")
            self.assertEqual(r1.cost_usd, 0.0)


class TestFastAPIGatewayIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_fastapi_endpoints_and_prometheus_exposition(self) -> None:
        cfg = load_config_from_dict(_async_fleet_config())
        async_router = AsyncFallbackRouter(
            cfg,
            transport=SimulatedAsyncTransport(fail_providers={"deepseek"}),
            sleep_fn=_noop_sleep,
        )
        app = create_fastapi_app(async_router)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # GET /health
            health_resp = await client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            health_data = health_resp.json()
            self.assertEqual(health_data["status"], "ok")
            self.assertEqual(health_data["healthy_providers"], 3)

            # GET /v1/models
            models_resp = await client.get("/v1/models")
            self.assertEqual(models_resp.status_code, 200)
            models_data = models_resp.json()
            self.assertEqual(models_data["object"], "list")
            self.assertEqual(len(models_data["data"]), 3)

            # POST /v1/chat/completions (DeepSeek fails -> Gemini succeeds)
            comp_resp = await client.post(
                "/v1/chat/completions",
                headers={
                    "X-Router-Role": "reviewer",
                    "X-Router-Feature": "pr-summary",
                },
                json={"messages": [{"role": "user", "content": "Review this diff"}]},
            )
            self.assertEqual(comp_resp.status_code, 200)
            self.assertEqual(comp_resp.headers["x-router-provider"], "gemini-flash")
            self.assertEqual(comp_resp.headers["x-router-fallback"], "true")
            self.assertEqual(comp_resp.headers["x-router-strategy"], "priority")
            self.assertIn("x-router-cost-usd", comp_resp.headers)
            body = comp_resp.json()
            self.assertEqual(body["object"], "chat.completion")
            self.assertEqual(body["router_metadata"]["role"], "reviewer")
            self.assertEqual(body["router_metadata"]["feature"], "pr-summary")

            # GET /v1/router/status
            status_resp = await client.get("/v1/router/status")
            self.assertEqual(status_resp.status_code, 200)
            status_data = status_resp.json()
            self.assertEqual(status_data["finops"]["by_role"]["reviewer"]["requests"], 1)
            ds_provider = next(p for p in status_data["providers"] if p["name"] == "deepseek-primary")
            self.assertEqual(ds_provider["circuit_state"], "open")

            # GET /metrics (Prometheus text exposition)
            prom_resp = await client.get("/metrics")
            self.assertEqual(prom_resp.status_code, 200)
            self.assertIn("text/plain", prom_resp.headers["content-type"])
            prom_text = prom_resp.text
            self.assertIn("# TYPE router_requests_total counter", prom_text)
            self.assertIn("router_requests_total 1", prom_text)
            self.assertIn('router_provider_circuit_state{provider="deepseek-primary"} 2', prom_text)
            self.assertIn('router_finops_cost_usd_total{scope="role",label="reviewer"}', prom_text)
            self.assertIn('router_provider_ewma_latency_ms{provider="gemini-flash"}', prom_text)

            # GET /metrics/json
            json_metrics_resp = await client.get("/metrics/json")
            self.assertEqual(json_metrics_resp.status_code, 200)
            self.assertEqual(json_metrics_resp.json()["total_successes"], 1)

            # Empty messages returns 422 validation error
            bad_resp = await client.post("/v1/chat/completions", json={"messages": []})
            self.assertEqual(bad_resp.status_code, 422)

    async def test_fastapi_returns_502_when_all_providers_fail(self) -> None:
        cfg = load_config_from_dict(
            {
                "router": {"name": "all-fail-gateway"},
                "retry": {"max_retries": 0},
                "providers": [
                    {
                        "name": "deepseek-primary",
                        "kind": "deepseek",
                        "priority": 1,
                        "model": "deepseek-chat",
                        "endpoint": "https://api.deepseek.com/v1/chat/completions",
                    }
                ],
            }
        )
        async_router = AsyncFallbackRouter(
            cfg,
            transport=SimulatedAsyncTransport(fail_providers={"deepseek"}),
            sleep_fn=_noop_sleep,
        )
        app = create_fastapi_app(async_router)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Trigger 502"}]},
            )
            self.assertEqual(resp.status_code, 502)
            detail = resp.json()["detail"]
            self.assertIn("attempts", detail)


async def _noop_sleep(_seconds: float) -> None:
    return None


if __name__ == "__main__":
    unittest.main()
