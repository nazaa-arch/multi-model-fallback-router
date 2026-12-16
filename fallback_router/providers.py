"""Provider request/response models and HTTP adapters (Claude, Gemini, Local LLM)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import ProviderConfig

TransportResponse = tuple[int, dict[str, str], bytes]
TransportFn = Callable[[str, dict[str, str], bytes, float], TransportResponse]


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
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> "ChatRequest":
        return cls(
            messages=(ChatMessage(role="user", content=prompt),),
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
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
    """Deterministic offline transport for dry-runs, demos, and simulations."""

    def __init__(self, fail_providers: set[str] | None = None) -> None:
        self.fail_providers = {name.strip() for name in (fail_providers or set()) if name.strip()}
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> TransportResponse:
        payload = json.loads(body.decode("utf-8"))
        self.calls.append({"url": url, "payload": payload})

        if "anthropic.com" in url or "x-api-key" in {k.lower() for k in headers}:
            if "claude" in self.fail_providers or any(
                p.startswith("claude") for p in self.fail_providers
            ):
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

        if "generativelanguage.googleapis.com" in url or ":generateContent" in url:
            if "gemini" in self.fail_providers or any(
                p.startswith("gemini") for p in self.fail_providers
            ):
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

        if "local" in self.fail_providers or any(
            p.startswith("local") for p in self.fail_providers
        ):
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
    """OpenAI-compatible adapter for local LLM gateways (Ollama, vLLM, llama.cpp)."""

    def build_request(self, request: ChatRequest) -> tuple[str, dict[str, str], bytes]:
        api_key = self.config.resolve_api_key()
        headers = {
            "content-type": "application/json",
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
                message="Local/OpenAI-compatible gateway returned empty choices",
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


def create_adapter(config: ProviderConfig) -> ProviderAdapter:
    """Factory returning the matching ProviderAdapter for a ProviderConfig."""
    kind = config.kind.lower()
    if kind == "claude":
        return ClaudeAdapter(config)
    if kind == "gemini":
        return GeminiAdapter(config)
    if kind in ("local", "openai_compatible"):
        return LocalLLMAdapter(config)
    raise ValueError(f"Unsupported provider kind: {config.kind!r}")
