"""Zero-dependency OpenAI-compatible HTTP gateway server built on http.server."""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .providers import ChatMessage, ChatRequest
from .router import AllProvidersFailedError, BudgetExceededError, FallbackRouter


def _build_openai_completion_payload(result_dict: dict[str, Any]) -> dict[str, Any]:
    usage = result_dict.get("usage") or {}
    input_tokens = int(usage.get("input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result_dict["used_model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result_dict["content"],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "router_metadata": {
            "used_provider": result_dict["used_provider"],
            "fallback_used": result_dict["fallback_used"],
            "strategy_used": result_dict.get("strategy_used", "priority"),
            "role": result_dict.get("role", "default"),
            "feature": result_dict.get("feature", "default"),
            "cost_usd": result_dict.get("cost_usd", 0.0),
            "total_latency_ms": result_dict["total_latency_ms"],
            "attempts": result_dict["attempts"],
        },
    }


def make_handler(router: FallbackRouter) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to a FallbackRouter instance."""

    class RouterHTTPHandler(BaseHTTPRequestHandler):
        server_version = "MultiModelFallbackRouter/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence noisy default stderr logging during tests unless overridden
            return

        def _send_json(
            self,
            status_code: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            encoded = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(encoded)

        def _send_text(
            self,
            status_code: int,
            text: str,
            content_type: str = "text/plain; version=0.0.4; charset=utf-8",
        ) -> None:
            encoded = text.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/status", "/v1/router/status"):
                self._send_json(HTTPStatus.OK, router.health_status())
                return
            if self.path == "/v1/models":
                self._send_json(HTTPStatus.OK, router.models_list())
                return
            if self.path == "/metrics":
                self._send_json(HTTPStatus.OK, router.metrics.snapshot())
                return
            if self.path == "/metrics/prometheus":
                self._send_text(HTTPStatus.OK, router.prometheus_metrics())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            raw_messages = body.get("messages")
            if not isinstance(raw_messages, list) or not raw_messages:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "'messages' must be a non-empty list"},
                )
                return

            messages = tuple(
                ChatMessage(
                    role=str(m.get("role", "user")),
                    content=str(m.get("content", "")),
                )
                for m in raw_messages
                if isinstance(m, dict)
            )
            if not messages:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "No valid message objects supplied"},
                )
                return

            req = ChatRequest(
                messages=messages,
                max_tokens=body.get("max_tokens"),
                temperature=body.get("temperature"),
                system=body.get("system"),
                role=body.get("role") or self.headers.get("X-Router-Role"),
                feature=body.get("feature") or self.headers.get("X-Router-Feature"),
                strategy=body.get("strategy") or self.headers.get("X-Router-Strategy"),
                max_cost_usd=body.get("max_cost_usd"),
                metadata=dict(body.get("metadata") or {}),
            )

            try:
                result = router.route(req)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except BudgetExceededError as exc:
                self._send_json(
                    HTTPStatus.PAYMENT_REQUIRED,
                    {
                        "error": str(exc),
                        "attempts": [
                            {
                                "provider": a.provider,
                                "status": a.status,
                                "error": a.error,
                            }
                            for a in exc.attempts
                        ],
                    },
                )
                return
            except AllProvidersFailedError as exc:
                self._send_json(
                    HTTPStatus.BAD_GATEWAY,
                    {
                        "error": str(exc),
                        "attempts": [
                            {
                                "provider": a.provider,
                                "status": a.status,
                                "status_code": a.status_code,
                                "error": a.error,
                            }
                            for a in exc.attempts
                        ],
                    },
                )
                return

            result_dict = result.to_dict()
            self._send_json(
                HTTPStatus.OK,
                _build_openai_completion_payload(result_dict),
                extra_headers={
                    "X-Router-Provider": result.used_provider,
                    "X-Router-Model": result.used_model,
                    "X-Router-Fallback": str(result.fallback_used).lower(),
                    "X-Router-Strategy": result.strategy_used,
                    "X-Router-Cost-USD": f"{result.cost_usd:.8f}",
                },
            )

    return RouterHTTPHandler


def create_http_server(
    router: FallbackRouter,
    host: str | None = None,
    port: int | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer ready to serve requests."""
    bind_host = host or router.config.server.host
    bind_port = port if port is not None else router.config.server.port
    handler_cls = make_handler(router)
    return ThreadingHTTPServer((bind_host, bind_port), handler_cls)
