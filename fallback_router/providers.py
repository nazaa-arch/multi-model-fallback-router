"""Provider request/response models and HTTP adapters (DeepSeek, Gemini, OpenRouter, OpenAI, Claude, Ollama, Local, Mock)."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .config import ProviderConfig

TransportResponse = tuple[int, dict[str, str], bytes]
TransportFn = Callable[[str, dict[str, str], bytes, float], TransportResponse]
AsyncTransportFn = Callable[[str, dict[str, str], bytes, float], Awaitable[TransportResponse]]


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class ChatRequest:
    messages: tuple[ChatMessage, ...]
    max_tokens: int | None = None
    temperature: float | None = None
    system: str | None = None
    role: str | None = None
    feature: str | None = None
    strategy: str | None = None
    max_cost_usd: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved_role(self) -> str:
        return self.role or str(self.metadata.get("role") or "default")

    @property
    def resolved_feature(self) -> str:
        return self.feature or str(self.metadata.get("feature") or "default")

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        role: str | None = None,
        feature: str | None = None,
        strategy: str | None = None,
        max_cost_usd: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ChatRequest":
        return cls(
            messages=(ChatMessage(role="user", content=prompt),),
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            role=role,
            feature=feature,
            strategy=strategy,
            max_cost_usd=max_cost_usd,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class ChatResponse:
    provider: str
    model: str
    content: str
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Structured error raised when a provider request fails."""

    def __init__(
        self,
        provider: str,
        kind: str,
        message: str,
        status_code: int | None = None,
        retryable: bool = True,
        retry_after: float | None = None,
        is_rate_limit: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.kind = kind
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after
        self.is_rate_limit = is_rate_limit


def estimate_input_tokens(request: ChatRequest) -> int:
    """Rough deterministic token estimate (~4 chars/token) for pre-flight cost estimation."""
    total_chars = len(request.system or "")
    for msg in request.messages:
        total_chars += len(msg.content)
    return max(1, (total_chars + 3) // 4)


def estimate_request_cost_usd(config: ProviderConfig, request: ChatRequest) -> float:
    """Estimate request cost in USD based on provider pricing and expected token counts."""
    in_tokens = estimate_input_tokens(request)
    out_tokens = request.max_tokens if request.max_tokens is not None else min(config.max_tokens, 256)
    return (
        (in_tokens * config.cost_per_1m_input_tokens)
        + (out_tokens * config.cost_per_1m_output_tokens)
    ) / 1_000_000.0


def calculate_usage_cost_usd(config: ProviderConfig, usage: dict[str, int]) -> float:
    """Calculate actual USD cost from returned provider token usage."""
    in_tokens = max(0, int(usage.get("input_tokens", 0)))
    out_tokens = max(0, int(usage.get("output_tokens", 0)))
    return (
        (in_tokens * config.cost_per_1m_input_tokens)
        + (out_tokens * config.cost_per_1m_output_tokens)
    ) / 1_000_000.0


def urllib_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout: float,
) -> TransportResponse:
    """Default stdlib urllib HTTP transport."""
    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        err_body = exc.read() if exc.fp else b""
        return exc.code, resp_headers, err_body
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Network error contacting {url}: {exc.reason}") from exc


class SimulatedTransport:
    """Deterministic offline transport for dry-runs, demos, and multi-provider simulations."""

    def __init__(self, fail_providers: set[str] | None = None) -> None:
        self.fail_providers = {name.strip().lower() for name in (fail_providers or set()) if name.strip()}
        self.calls: list[dict[str, Any]] = []

    def _should_fail(self, kind: str) -> bool:
        return kind in self.fail_providers or any(p.startswith(kind) for p in self.fail_providers)

    def __call__(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> TransportResponse:
        payload = json.loads(body.decode("utf-8"))
        self.calls.append({"url": url, "headers": headers, "payload": payload})
        url_l = url.lower()
        header_keys = {k.lower() for k in headers}

        if "anthropic.com" in url_l or "x-api-key" in header_keys:
            if self._should_fail("claude"):
                return (
                    429,
                    {"retry-after": "2"},
                    json.dumps(
                        {"error": {"type": "rate_limit_error", "message": "Claude rate limit exceeded"}}
                    ).encode("utf-8"),
                )
            return (
                200,
                {},
                json.dumps(
                    {
                        "id": "msg_sim_01",
                        "model": payload.get("model", "claude-sonnet-4-5"),
                        "content": [
                            {
                                "type": "text",
                                "text": "[Simulated Claude] Response generated via primary tier.",
                            }
                        ],
                        "usage": {"input_tokens": 18, "output_tokens": 12},
                    }
                ).encode("utf-8"),
            )

        if "generativelanguage.googleapis.com" in url_l or ":generatecontent" in url_l:
            if self._should_fail("gemini"):
                return (
                    503,
                    {},
                    json.dumps(
                        {"error": {"code": 503, "message": "Gemini service temporarily unavailable"}}
                    ).encode("utf-8"),
                )
            return (
                200,
                {},
                json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": "[Simulated Gemini] Response generated via secondary tier."
                                        }
                                    ]
                                }
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 18,
                            "candidatesTokenCount": 11,
                        },
                    }
                ).encode("utf-8"),
            )

        if "deepseek.com" in url_l:
            if self._should_fail("deepseek"):
                return (
                    429,
                    {"retry-after": "1"},
                    json.dumps({"error": {"message": "DeepSeek rate limit exceeded"}}).encode("utf-8"),
                )
            return (
                200,
                {},
                json.dumps(
                    {
                        "id": "chatcmpl-deepseek-sim",
                        "model": payload.get("model", "deepseek-chat"),
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "[Simulated DeepSeek] Cost-optimized response.",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 14},
                    }
                ).encode("utf-8"),
            )

        if "openrouter.ai" in url_l:
            if self._should_fail("openrouter"):
                return (
                    503,
                    {},
                    json.dumps({"error": {"message": "OpenRouter upstream overloaded"}}).encode("utf-8"),
                )
            return (
                200,
                {},
                json.dumps(
                    {
                        "id": "chatcmpl-openrouter-sim",
                        "model": payload.get("model", "openrouter/auto"),
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "[Simulated OpenRouter] Aggregated route response.",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 15},
                    }
                ).encode("utf-8"),
            )

        if "api.openai.com" in url_l:
            if self._should_fail("openai"):
                return (
                    500,
                    {},
                    json.dumps({"error": {"message": "OpenAI internal server error"}}).encode("utf-8"),
                )
            return (
                200,
                {},
                json.dumps(
                    {
                        "id": "chatcmpl-openai-sim",
                        "model": payload.get("model", "gpt-4o-mini"),
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "[Simulated OpenAI] Primary completion response.",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 22, "completion_tokens": 16},
                    }
                ).encode("utf-8"),
            )

        if self._should_fail("local") or self._should_fail("ollama"):
            return (
                502,
                {},
                json.dumps({"error": {"message": "Local LLM gateway unreachable"}}).encode("utf-8"),
            )

        return (
            200,
            {},
            json.dumps(
                {
                    "id": "chatcmpl-sim-01",
                    "model": payload.get("model", "local-llm"),
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "[Simulated Local LLM] Response generated via local failover gateway.",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 13},
                }
            ).encode("utf-8"),
        )


def _parse_retry_after(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def _is_retryable_status(status_code: int, retry_statuses: tuple[int, ...]) -> bool:
    return status_code in retry_statuses or status_code >= 500


def _extract_error_message(body: bytes, status_code: int) -> str:
    try:
        decoded = json.loads(body.decode("utf-8"))
        if isinstance(decoded, dict):
            err = decoded.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str):
                return err
            if decoded.get("message"):
                return str(decoded["message"])
    except Exception:
        pass
    text = body.decode("utf-8", errors="replace").strip()
    return text or f"HTTP {status_code}"


class ProviderAdapter:
    """Base adapter for translating unified ChatRequest into vendor payloads."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    def build_request(self, request: ChatRequest) -> tuple[str, dict[str, str], bytes]:
        raise NotImplementedError

    def parse_response(self, body: bytes) -> ChatResponse:
        raise NotImplementedError

    def _handle_http_result(
        self,
        status_code: int,
        resp_headers: dict[str, str],
        resp_body: bytes,
        retry_statuses: tuple[int, ...],
    ) -> ChatResponse:
        if 200 <= status_code < 300:
            return self.parse_response(resp_body)

        msg = _extract_error_message(resp_body, status_code)
        retry_after = _parse_retry_after(resp_headers)
        is_rate_limit = status_code == 429 or "rate limit" in msg.lower() or "quota" in msg.lower()
        retryable = _is_retryable_status(status_code, retry_statuses)
        raise ProviderError(
            provider=self.config.name,
            kind=self.config.kind,
            message=f"{self.config.name} ({self.config.kind}) HTTP {status_code}: {msg}",
            status_code=status_code,
            retryable=retryable,
            retry_after=retry_after,
            is_rate_limit=is_rate_limit,
        )

    def invoke(
        self,
        request: ChatRequest,
        transport: TransportFn,
        retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504),
    ) -> ChatResponse:
        url, headers, body = self.build_request(request)
        try:
            status_code, resp_headers, resp_body = transport(
                url, headers, body, self.config.timeout_seconds
            )
        except ProviderError:
            raise
        except TimeoutError as exc:
            raise ProviderError(
                provider=self.config.name,
                kind=self.config.kind,
                message=f"Request timed out after {self.config.timeout_seconds}s: {exc}",
                status_code=504,
                retryable=True,
            ) from exc
        except (ConnectionError, OSError) as exc:
            raise ProviderError(
                provider=self.config.name,
                kind=self.config.kind,
                message=f"Connection error: {exc}",
                status_code=None,
                retryable=True,
            ) from exc

        return self._handle_http_result(status_code, resp_headers, resp_body, retry_statuses)

    async def invoke_async(
        self,
        request: ChatRequest,
        transport: AsyncTransportFn,
        retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504),
    ) -> ChatResponse:
        url, headers, body = self.build_request(request)
        try:
            status_code, resp_headers, resp_body = await transport(
                url, headers, body, self.config.timeout_seconds
            )
        except ProviderError:
            raise
        except TimeoutError as exc:
            raise ProviderError(
                provider=self.config.name,
                kind=self.config.kind,
                message=f"Request timed out after {self.config.timeout_seconds}s: {exc}",
                status_code=504,
                retryable=True,
            ) from exc
        except (ConnectionError, OSError) as exc:
            raise ProviderError(
                provider=self.config.name,
                kind=self.config.kind,
                message=f"Connection error: {exc}",
                status_code=None,
                retryable=True,
            ) from exc

        return self._handle_http_result(status_code, resp_headers, resp_body, retry_statuses)


class ClaudeAdapter(ProviderAdapter):
    """Anthropic Claude Messages API adapter."""

    def build_request(self, request: ChatRequest) -> tuple[str, dict[str, str], bytes]:
        api_key = self.config.resolve_api_key()
        headers = {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
            **self.config.headers,
        }
        if api_key:
            headers["x-api-key"] = api_key

        system_parts = [request.system] if request.system else []
        messages_payload: list[dict[str, str]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                messages_payload.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": request.max_tokens or self.config.max_tokens,
            "temperature": (
                request.temperature if request.temperature is not None else self.config.temperature
            ),
            "messages": messages_payload,
        }
        if system_parts:
            payload["system"] = "\n".join(system_parts)

        return self.config.endpoint, headers, json.dumps(payload).encode("utf-8")

    def parse_response(self, body: bytes) -> ChatResponse:
        data = json.loads(body.decode("utf-8"))
        blocks = data.get("content") or []
        text_parts = [
            str(block.get("text", ""))
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        content = "".join(text_parts).strip()
        if not content:
            raise ProviderError(
                provider=self.config.name,
                kind=self.config.kind,
                message="Claude returned an empty response body",
                retryable=True,
            )
        usage_raw = data.get("usage") or {}
        usage = {
            "input_tokens": int(usage_raw.get("input_tokens", 0)),
            "output_tokens": int(usage_raw.get("output_tokens", 0)),
        }
        return ChatResponse(
            provider=self.config.name,
            model=str(data.get("model", self.config.model)),
            content=content,
            usage=usage,
            raw=data,
        )


class GeminiAdapter(ProviderAdapter):
    """Google Gemini generateContent API adapter."""

    def build_request(self, request: ChatRequest) -> tuple[str, dict[str, str], bytes]:
        api_key = self.config.resolve_api_key()
        headers = {
            "content-type": "application/json",
            **self.config.headers,
        }
        if api_key:
            headers["x-goog-api-key"] = api_key

        endpoint = self.config.endpoint.format(model=self.config.model)

        system_parts = [request.system] if request.system else []
        contents: list[dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
                continue
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": msg.content}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": request.max_tokens or self.config.max_tokens,
                "temperature": (
                    request.temperature if request.temperature is not None else self.config.temperature
                ),
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}

        return endpoint, headers, json.dumps(payload).encode("utf-8")

    def parse_response(self, body: bytes) -> ChatResponse:
        data = json.loads(body.decode("utf-8"))
        candidates = data.get("candidates") or []
        text_parts: list[str] = []
        if candidates and isinstance(candidates[0], dict):
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            for part in parts:
                if isinstance(part, dict) and "text" in part:
                    text_parts.append(str(part["text"]))

        content = "".join(text_parts).strip()
        if not content:
            raise ProviderError(
                provider=self.config.name,
                kind=self.config.kind,
                message="Gemini returned no text candidates",
                retryable=True,
            )

        usage_raw = data.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(usage_raw.get("promptTokenCount", 0)),
            "output_tokens": int(usage_raw.get("candidatesTokenCount", 0)),
        }
        return ChatResponse(
            provider=self.config.name,
            model=self.config.model,
            content=content,
            usage=usage,
            raw=data,
        )


class LocalLLMAdapter(ProviderAdapter):
    """OpenAI-compatible adapter for local & cloud OpenAI-schema gateways."""

    def _extra_headers(self) -> dict[str, str]:
        return {}

    def build_request(self, request: ChatRequest) -> tuple[str, dict[str, str], bytes]:
        api_key = self.config.resolve_api_key()
        headers = {
            "content-type": "application/json",
            **self._extra_headers(),
            **self.config.headers,
        }
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"

        messages_payload: list[dict[str, str]] = []
        if request.system:
            messages_payload.append({"role": "system", "content": request.system})
        for msg in request.messages:
            messages_payload.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages_payload,
            "max_tokens": request.max_tokens or self.config.max_tokens,
            "temperature": (
                request.temperature if request.temperature is not None else self.config.temperature
            ),
        }
        return self.config.endpoint, headers, json.dumps(payload).encode("utf-8")

    def parse_response(self, body: bytes) -> ChatResponse:
        data = json.loads(body.decode("utf-8"))
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = str(message.get("content", "")).strip()
        if not content:
            raise ProviderError(
                provider=self.config.name,
                kind=self.config.kind,
                message=f"{self.config.name} returned empty choices",
                retryable=True,
            )
        usage_raw = data.get("usage") or {}
        usage = {
            "input_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "output_tokens": int(usage_raw.get("completion_tokens", 0)),
        }
        return ChatResponse(
            provider=self.config.name,
            model=str(data.get("model", self.config.model)),
            content=content,
            usage=usage,
            raw=data,
        )


class DeepSeekAdapter(LocalLLMAdapter):
    """DeepSeek OpenAI-compatible chat completions adapter."""


class OpenAIAdapter(LocalLLMAdapter):
    """OpenAI chat completions adapter."""


class OllamaAdapter(LocalLLMAdapter):
    """Ollama local OpenAI-compatible adapter."""


class OpenRouterAdapter(LocalLLMAdapter):
    """OpenRouter aggregator adapter with recommended attribution headers."""

    def _extra_headers(self) -> dict[str, str]:
        return {
            "HTTP-Referer": "https://github.com/nazaa-arch/multi-model-fallback-router",
            "X-Title": "multi-model-fallback-router",
        }


class MockAdapter(ProviderAdapter):
    """Deterministic zero-key offline provider for local dev, CI, and fallback testing."""

    def _deterministic_response(self, request: ChatRequest) -> ChatResponse:
        prompt_text = " ".join(m.content for m in request.messages).strip()
        digest = hashlib.sha256(
            f"{self.config.name}:{self.config.model}:{prompt_text}".encode("utf-8")
        ).hexdigest()[:8]
        in_tokens = estimate_input_tokens(request)
        content = (
            f"[Mock:{self.config.model}#{digest}] Deterministic offline reply for: "
            f"{prompt_text[:80]}"
        ).strip()
        out_tokens = max(1, (len(content) + 3) // 4)
        return ChatResponse(
            provider=self.config.name,
            model=self.config.model,
            content=content,
            usage={"input_tokens": in_tokens, "output_tokens": out_tokens},
            raw={"mock": True, "digest": digest},
        )

    def build_request(self, request: ChatRequest) -> tuple[str, dict[str, str], bytes]:
        payload = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        }
        return self.config.endpoint, {}, json.dumps(payload).encode("utf-8")

    def parse_response(self, body: bytes) -> ChatResponse:
        data = json.loads(body.decode("utf-8"))
        return ChatResponse(
            provider=self.config.name,
            model=str(data.get("model", self.config.model)),
            content=str(data.get("content", "")),
            usage=dict(data.get("usage") or {}),
            raw=data,
        )

    def invoke(
        self,
        request: ChatRequest,
        transport: TransportFn,
        retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504),
    ) -> ChatResponse:
        return self._deterministic_response(request)

    async def invoke_async(
        self,
        request: ChatRequest,
        transport: AsyncTransportFn,
        retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504),
    ) -> ChatResponse:
        return self._deterministic_response(request)


def create_adapter(config: ProviderConfig) -> ProviderAdapter:
    """Factory returning the matching ProviderAdapter for a ProviderConfig."""
    kind = config.kind.lower()
    if kind == "claude":
        return ClaudeAdapter(config)
    if kind == "gemini":
        return GeminiAdapter(config)
    if kind == "deepseek":
        return DeepSeekAdapter(config)
    if kind == "openrouter":
        return OpenRouterAdapter(config)
    if kind == "openai":
        return OpenAIAdapter(config)
    if kind == "ollama":
        return OllamaAdapter(config)
    if kind == "mock":
        return MockAdapter(config)
    if kind in ("local", "openai_compatible"):
        return LocalLLMAdapter(config)
    raise ValueError(f"Unsupported provider kind: {config.kind!r}")
