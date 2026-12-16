"""Configuration schema, validation, and YAML/JSON loading."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .yaml_loader import parse_yaml

SUPPORTED_PROVIDER_KINDS = {"claude", "gemini", "local", "openai_compatible"}


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 1
    base_delay_ms: int = 200
    max_delay_ms: int = 2000
    backoff_multiplier: float = 2.0
    retry_on_status: tuple[int, ...] = (429, 500, 502, 503, 504)


@dataclass(frozen=True)
class CircuitBreakerConfig:
    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    half_open_max_calls: int = 1


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    kind: str
    model: str
    endpoint: str
    api_key_env: str = ""
    api_key: str = ""
    timeout_seconds: float = 15.0
    priority: int = 1
    enabled: bool = True
    max_tokens: int = 1024
    temperature: float = 0.2
    headers: dict[str, str] = field(default_factory=dict)

    def resolve_api_key(self) -> str:
        """Resolve API key from explicit config or configured environment variable."""
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""


@dataclass(frozen=True)
class RouterConfig:
    name: str = "multi-model-fallback-router"
    providers: tuple[ProviderConfig, ...] = ()
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def _validate_provider(raw: dict[str, Any], index: int) -> ProviderConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"providers[{index}] must be a mapping")

    name = str(raw.get("name", "")).strip()
    kind = str(raw.get("kind", "")).strip().lower()
    model = str(raw.get("model", "")).strip()
    endpoint = str(raw.get("endpoint", "")).strip()

    if not name:
        raise ValueError(f"providers[{index}].name is required")
    if kind not in SUPPORTED_PROVIDER_KINDS:
        raise ValueError(
            f"providers[{index}].kind={kind!r} unsupported; expected one of {sorted(SUPPORTED_PROVIDER_KINDS)}"
        )
    if not model:
        raise ValueError(f"providers[{index}].model is required")
    if not endpoint:
        raise ValueError(f"providers[{index}].endpoint is required")

    timeout_seconds = float(raw.get("timeout_seconds", 15.0))
    if timeout_seconds <= 0:
        raise ValueError(f"providers[{index}].timeout_seconds must be > 0")

    priority = int(raw.get("priority", index + 1))
    max_tokens = int(raw.get("max_tokens", 1024))
    if max_tokens <= 0:
        raise ValueError(f"providers[{index}].max_tokens must be > 0")

    temperature = float(raw.get("temperature", 0.2))
    raw_headers = raw.get("headers") or {}
    if not isinstance(raw_headers, dict):
        raise ValueError(f"providers[{index}].headers must be a mapping")
    headers = {str(k): str(v) for k, v in raw_headers.items()}

    return ProviderConfig(
        name=name,
        kind=kind,
        model=model,
        endpoint=endpoint,
        api_key_env=str(raw.get("api_key_env", "")).strip(),
        api_key=str(raw.get("api_key", "")).strip(),
        timeout_seconds=timeout_seconds,
        priority=priority,
        enabled=bool(raw.get("enabled", True)),
        max_tokens=max_tokens,
        temperature=temperature,
        headers=headers,
    )


def load_config_from_dict(data: dict[str, Any]) -> RouterConfig:
    """Validate and construct a RouterConfig from a parsed dictionary."""
    if not isinstance(data, dict):
        raise ValueError("Router config root must be a mapping")

    router_meta = data.get("router") or {}
    if not isinstance(router_meta, dict):
        raise ValueError("'router' section must be a mapping")

    raw_providers = data.get("providers")
    if not isinstance(raw_providers, list) or not raw_providers:
        raise ValueError("'providers' must be a non-empty list")

    providers = [_validate_provider(item, idx) for idx, item in enumerate(raw_providers)]
    names = [p.name for p in providers]
    if len(set(names)) != len(names):
        raise ValueError("Provider names must be unique")

    if not any(p.enabled for p in providers):
        raise ValueError("At least one provider must be enabled")

    providers.sort(key=lambda p: p.priority)

    raw_retry = data.get("retry") or {}
    if not isinstance(raw_retry, dict):
        raise ValueError("'retry' section must be a mapping")
    retry_statuses = tuple(
        int(code) for code in raw_retry.get("retry_on_status", [429, 500, 502, 503, 504])
    )
    retry = RetryPolicy(
        max_retries=max(0, int(raw_retry.get("max_retries", 1))),
        base_delay_ms=max(0, int(raw_retry.get("base_delay_ms", 200))),
        max_delay_ms=max(0, int(raw_retry.get("max_delay_ms", 2000))),
        backoff_multiplier=max(1.0, float(raw_retry.get("backoff_multiplier", 2.0))),
        retry_on_status=retry_statuses,
    )

    raw_cb = data.get("circuit_breaker") or {}
    if not isinstance(raw_cb, dict):
        raise ValueError("'circuit_breaker' section must be a mapping")
    failure_threshold = int(raw_cb.get("failure_threshold", 3))
    cooldown_seconds = float(raw_cb.get("cooldown_seconds", 30.0))
    half_open_max_calls = int(raw_cb.get("half_open_max_calls", 1))
    if failure_threshold < 1:
        raise ValueError("circuit_breaker.failure_threshold must be >= 1")
    if cooldown_seconds < 0:
        raise ValueError("circuit_breaker.cooldown_seconds must be >= 0")
    if half_open_max_calls < 1:
        raise ValueError("circuit_breaker.half_open_max_calls must be >= 1")
    circuit_breaker = CircuitBreakerConfig(
        failure_threshold=failure_threshold,
        cooldown_seconds=cooldown_seconds,
        half_open_max_calls=half_open_max_calls,
    )

    raw_server = data.get("server") or {}
    if not isinstance(raw_server, dict):
        raise ValueError("'server' section must be a mapping")
    server = ServerConfig(
        host=str(raw_server.get("host", "127.0.0.1")),
        port=int(raw_server.get("port", 8080)),
    )

    return RouterConfig(
        name=str(router_meta.get("name", "multi-model-fallback-router")),
        providers=tuple(providers),
        retry=retry,
        circuit_breaker=circuit_breaker,
        server=server,
    )


def load_config(path: str | Path) -> RouterConfig:
    """Load a RouterConfig from a YAML or JSON configuration file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
    else:
        parsed = parse_yaml(raw_text)

    if not isinstance(parsed, dict):
        raise ValueError(f"Config file {file_path} must decode to a mapping")
    return load_config_from_dict(parsed)
