"""Optional FastAPI ASGI adapter for production uvicorn deployments."""

from __future__ import annotations

from typing import Any

from .providers import ChatMessage, ChatRequest
from .router import AllProvidersFailedError, FallbackRouter
from .server import _build_openai_completion_payload


def create_fastapi_app(router: FallbackRouter) -> Any:
    """Create a FastAPI application wrapping FallbackRouter.

    FastAPI is optional; core routing and `fallback_router.server` work with the
    Python standard library alone.
    """
    try:
        from fastapi import FastAPI, HTTPException, Response
        from pydantic import BaseModel
    except ImportError as exc:  # pragma: no cover - optional extra
        raise RuntimeError(
            "FastAPI is not installed. Run `pip install fastapi uvicorn` or use "
            "`python -m fallback_router serve` for the zero-dependency stdlib server."
        ) from exc

    class MessageInput(BaseModel):
        role: str = "user"
        content: str

    class CompletionInput(BaseModel):
        messages: list[MessageInput]
        max_tokens: int | None = None
        temperature: float | None = None
        system: str | None = None

    app = FastAPI(title="Multi-Model Fallback Router", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return router.health_status()

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return router.metrics.snapshot()

    @app.post("/v1/chat/completions")
    def chat_completions(body: CompletionInput, response: Response) -> dict[str, Any]:
        req = ChatRequest(
            messages=tuple(ChatMessage(role=m.role, content=m.content) for m in body.messages),
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            system=body.system,
        )
        try:
            result = router.route(req)
        except AllProvidersFailedError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        response.headers["X-Router-Provider"] = result.used_provider
        response.headers["X-Router-Model"] = result.used_model
        response.headers["X-Router-Fallback"] = str(result.fallback_used).lower()
        return _build_openai_completion_payload(result.to_dict())

    return app
