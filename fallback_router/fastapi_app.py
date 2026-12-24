"""Production async FastAPI OpenAI-compatible HTTP gateway with Prometheus metrics."""

from contextlib import asynccontextmanager
from typing import Any

from .async_router import AsyncFallbackRouter
from .config import RouterConfig
from .providers import ChatMessage, ChatRequest
from .router import AllProvidersFailedError, BudgetExceededError, FallbackRouter
from .server import _build_openai_completion_payload

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def create_fastapi_app(
    router: AsyncFallbackRouter | FallbackRouter | RouterConfig,
) -> Any:
    """Create an async FastAPI ASGI application wrapping AsyncFallbackRouter or FallbackRouter.

    Exposes:
      - GET  /health
      - GET  /v1/models
      - POST /v1/chat/completions
      - GET  /v1/router/status
      - GET  /metrics        (Prometheus text exposition format)
      - GET  /metrics/json   (Structured JSON metrics + FinOps ledger)
    """
    try:
        from fastapi import FastAPI, Header, HTTPException, Response
        from fastapi.responses import PlainTextResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover - optional extra
        raise RuntimeError(
            "FastAPI is not installed. Run `pip install -e '.[fastapi]'` or use "
            "`python -m fallback_router serve` for the zero-dependency stdlib server."
        ) from exc

    managed_async_router = isinstance(router, RouterConfig)
    active_router: AsyncFallbackRouter | FallbackRouter = (
        AsyncFallbackRouter(router) if isinstance(router, RouterConfig) else router
    )
    is_async = isinstance(active_router, AsyncFallbackRouter)

    class MessageInput(BaseModel):
        role: str = "user"
        content: str

    class CompletionInput(BaseModel):
        messages: list[MessageInput] = Field(..., min_length=1)
        model: str | None = None
        max_tokens: int | None = None
        temperature: float | None = None
        system: str | None = None
        role: str | None = None
        feature: str | None = None
        strategy: str | None = None
        max_cost_usd: float | None = None
        metadata: dict[str, Any] = Field(default_factory=dict)

    @asynccontextmanager
    async def lifespan(_app: Any):
        try:
            yield
        finally:
            if managed_async_router and isinstance(active_router, AsyncFallbackRouter):
                await active_router.aclose()

    app = FastAPI(
        title="Multi-Model Fallback Router",
        version="1.0.0",
        description="Production anti-downtime, cost-optimized multi-provider LLM gateway.",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        status = active_router.health_status()
        healthy_providers = sum(
            1 for p in status["providers"] if p["enabled"] and p["circuit_state"] != "open"
        )
        return {
            "status": "ok" if healthy_providers > 0 else "degraded",
            "router": status["router"],
            "strategy": status["strategy"],
            "healthy_providers": healthy_providers,
            "total_providers": len(status["providers"]),
            "providers": status["providers"],
            "metrics": status["metrics"],
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return active_router.models_list()

    @app.get("/v1/router/status")
    async def router_status() -> dict[str, Any]:
        return active_router.health_status()

    @app.get("/metrics")
    async def prometheus_metrics() -> Any:
        body = active_router.prometheus_metrics()
        return PlainTextResponse(content=body, media_type=PROMETHEUS_CONTENT_TYPE)

    @app.get("/metrics/json")
    async def json_metrics() -> dict[str, Any]:
        return active_router.metrics.snapshot()

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: CompletionInput,
        response: Response,
        x_router_strategy: str | None = Header(default=None),
        x_router_role: str | None = Header(default=None),
        x_router_feature: str | None = Header(default=None),
        x_router_max_cost_usd: float | None = Header(default=None),
    ) -> dict[str, Any]:
        req = ChatRequest(
            messages=tuple(ChatMessage(role=m.role, content=m.content) for m in body.messages),
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            system=body.system,
            role=body.role or x_router_role,
            feature=body.feature or x_router_feature,
            strategy=body.strategy or x_router_strategy,
            max_cost_usd=(
                body.max_cost_usd if body.max_cost_usd is not None else x_router_max_cost_usd
            ),
            metadata=body.metadata,
        )
        try:
            if is_async:
                result = await active_router.route(req)  # type: ignore[misc]
            else:
                result = active_router.route(req)  # type: ignore[assignment]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BudgetExceededError as exc:
            raise HTTPException(
                status_code=402,
                detail={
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
            ) from exc
        except AllProvidersFailedError as exc:
            raise HTTPException(
                status_code=502,
                detail={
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
            ) from exc

        response.headers["X-Router-Provider"] = result.used_provider
        response.headers["X-Router-Model"] = result.used_model
        response.headers["X-Router-Fallback"] = str(result.fallback_used).lower()
        response.headers["X-Router-Strategy"] = result.strategy_used
        response.headers["X-Router-Cost-USD"] = f"{result.cost_usd:.8f}"
        response.headers["X-Router-Latency-MS"] = f"{result.total_latency_ms:.2f}"
        return _build_openai_completion_payload(result.to_dict())

    return app
