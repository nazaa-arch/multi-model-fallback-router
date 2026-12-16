import json
import unittest

from fallback_router.config import load_config_from_dict
from fallback_router.providers import ChatMessage, ChatRequest, SimulatedTransport
from fallback_router.router import AllProvidersFailedError, FallbackRouter


def _sample_config(max_retries: int = 1, failure_threshold: int = 2) -> dict:
    return {
        "router": {"name": "test-router"},
        "retry": {
            "max_retries": max_retries,
            "base_delay_ms": 50,
            "max_delay_ms": 200,
            "backoff_multiplier": 2.0,
            "retry_on_status": [429, 500, 502, 503, 504],
        },
        "circuit_breaker": {
            "failure_threshold": failure_threshold,
            "cooldown_seconds": 30,
            "half_open_max_calls": 1,
        },
        "providers": [
            {
                "name": "claude-primary",
                "kind": "claude",
                "priority": 1,
                "model": "claude-sonnet-4-5",
                "endpoint": "https://api.anthropic.com/v1/messages",
                "api_key": "test-claude-key",
            },
            {
                "name": "gemini-secondary",
                "kind": "gemini",
                "priority": 2,
                "model": "gemini-2.5-flash",
                "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                "api_key": "test-gemini-key",
            },
            {
                "name": "local-ollama",
                "kind": "local",
                "priority": 3,
                "model": "llama3.2",
                "endpoint": "http://127.0.0.1:11434/v1/chat/completions",
            },
        ],
    }


class TestProvidersAndRouter(unittest.TestCase):
    def test_primary_success_without_fallback(self) -> None:
        cfg = load_config_from_dict(_sample_config())
        transport = SimulatedTransport()
        router = FallbackRouter(cfg, transport=transport, sleep_fn=lambda _: None)

        res = router.route(ChatRequest.from_prompt("Hello", system="Be concise"))
        self.assertEqual(res.used_provider, "claude-primary")
        self.assertFalse(res.fallback_used)
        self.assertEqual(len(res.attempts), 1)
        self.assertIn("Simulated Claude", res.response.content)
        self.assertEqual(transport.calls[0]["payload"]["system"], "Be concise")

    def test_failover_from_claude_to_gemini_to_local(self) -> None:
        cfg = load_config_from_dict(_sample_config(max_retries=1, failure_threshold=3))
        transport = SimulatedTransport(fail_providers={"claude", "gemini"})
        sleeps: list[float] = []
        router = FallbackRouter(cfg, transport=transport, sleep_fn=sleeps.append)

        res = router.route(ChatRequest.from_prompt("Route to local gateway"))
        self.assertEqual(res.used_provider, "local-ollama")
        self.assertTrue(res.fallback_used)
        self.assertIn("Simulated Local LLM", res.response.content)

        # Claude attempted once (retry-after=2 trips circuit breaker immediately),
        # Gemini retried once (2 attempts), Local succeeded (1 attempt)
        statuses = [(a.provider, a.status, a.rate_limited) for a in res.attempts]
        self.assertEqual(
            statuses,
            [
                ("claude-primary", "failed", True),
                ("gemini-secondary", "failed", False),
                ("gemini-secondary", "failed", False),
                ("local-ollama", "success", False),
            ],
        )
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 0.0)

        # Second call skips claude-primary because its circuit is now OPEN
        res2 = router.route(ChatRequest.from_prompt("Second request"))
        self.assertEqual(res2.attempts[0].provider, "claude-primary")
        self.assertEqual(res2.attempts[0].status, "skipped_circuit_open")
        self.assertEqual(res2.used_provider, "local-ollama")

    def test_non_retryable_401_fails_over_immediately_without_retry(self) -> None:
        cfg = load_config_from_dict(_sample_config(max_retries=2, failure_threshold=2))
        seen_urls: list[str] = []

        def custom_transport(url: str, headers: dict, body: bytes, timeout: float):
            seen_urls.append(url)
            if "anthropic.com" in url:
                return 401, {}, json.dumps({"error": {"message": "Invalid API key"}}).encode()
            return (
                200,
                {},
                json.dumps(
                    {
                        "candidates": [{"content": {"parts": [{"text": "Gemini handled it"}]}}],
                        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 4},
                    }
                ).encode(),
            )

        router = FallbackRouter(cfg, transport=custom_transport, sleep_fn=lambda _: None)
        req = ChatRequest(
            messages=(
                ChatMessage(role="system", content="System msg"),
                ChatMessage(role="user", content="Hi"),
            )
        )
        res = router.route(req)
        self.assertEqual(res.used_provider, "gemini-secondary")
        self.assertTrue(res.fallback_used)
        # Claude called only once despite max_retries=2 because 401 is non-retryable
        self.assertEqual(len(seen_urls), 2)

    def test_timeout_triggers_retry_and_failover(self) -> None:
        cfg = load_config_from_dict(_sample_config(max_retries=1, failure_threshold=5))
        calls = {"claude": 0}

        def timeout_transport(url: str, headers: dict, body: bytes, timeout: float):
            if "anthropic.com" in url:
                calls["claude"] += 1
                raise TimeoutError("timed out")
            return (
                200,
                {},
                json.dumps(
                    {
                        "candidates": [{"content": {"parts": [{"text": "Recovered on Gemini"}]}}]
                    }
                ).encode(),
            )

        router = FallbackRouter(cfg, transport=timeout_transport, sleep_fn=lambda _: None)
        res = router.route(ChatRequest.from_prompt("Ping"))
        self.assertEqual(calls["claude"], 2)
        self.assertEqual(res.used_provider, "gemini-secondary")

    def test_all_providers_failed_raises_structured_error(self) -> None:
        cfg = load_config_from_dict(_sample_config(max_retries=0))
        transport = SimulatedTransport(fail_providers={"claude", "gemini", "local"})
        router = FallbackRouter(cfg, transport=transport, sleep_fn=lambda _: None)

        with self.assertRaises(AllProvidersFailedError) as ctx:
            router.route(ChatRequest.from_prompt("Will fail"))
        self.assertEqual(len(ctx.exception.attempts), 3)
        self.assertEqual(router.metrics.snapshot()["total_failures"], 1)


if __name__ == "__main__":
    unittest.main()
