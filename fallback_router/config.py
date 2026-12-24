"""Configuration schema, validation, and YAML/JSON loading."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .yaml_loader import parse_yaml

SUPPORTED_PROVIDER_KINDS = {
    "claude",
    "gemini",
    "deepseek",
    "openrouter",
    "openai",
    "ollama",
    "local",
    "openai_compatible",
    "mock",
}


class RoutingStrategy(str, Enum):
    PRIORITY = "priority"
    LOWEST_COST = "lowest-cost"
    LOWEST_LATENCY = "lowest-latency"
    BUDGET_CAPPED = "budget-capped"

    @classmethod
    def parse(cls, value: str | "RoutingStrategy" | None) -> "RoutingStrategy":
        if isinstance(value, cls):
            return value
        if not value:
            return cls.PRIORITY
        normalized = str(value).strip().lower().replace("_", "-")
        for member in cls:
            if member.value == normalized:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unsupported routing strategy {value!r}; expected one of {valid}")


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 1
    base_delay_ms: int = 200
    max_delay_ms: int = 2000
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.2
    retry_on_status: tuple[int, ...] = (429, 500, 502, 503, 504)


@dataclass(frozen=True)
class CircuitBreakerConfig:
    failure_threshold: int = 3
    failure_rate_threshold: float = 0.5
    min_samples_for_rate: int = 5
    window_size: int = 20
    cooldown_seconds: float = 30.0
    half_open_max_calls: int = 1
    half_open_success_threshold: int = 1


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
    cost_per_1m_input_tokens: float = 0.0
    cost_per_1m_output_tokens: float = 0.0
    initial_latency_ms: float = 250.0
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
    strategy: RoutingStrategy = RoutingStrategy.PRIORITY
    ewma_alpha: float = 0.3
    budgets: dict[str, float] = field(default_factory=dict)
    providers: tuple[ProviderConfig, ...] = ()
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


DEFAULT_ENDPOINTS: dict[str, str] = {
    "claude": "https://api.anthropic.com/v1/messages",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "ollama": "http://127.0.0.1:11434/v1/chat/completions",
    "local": "http://127.0.0.1:11434/v1/chat/completions",
    "mock": "mock://offline-deterministic",
}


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
            f"providers[{index}].kind={kind!r} unsupported; "
            f"expected one of {sorted(SUPPORTED_PROVIDER_KINDS)}"
        )
    if not model:
        raise ValueError(f"providers[{index}].model is required")
    if not endpoint:
        if kind == "mock":
            endpoint = DEFAULT_ENDPOINTS["mock"]
        else:
            raise ValueError(f"providers[{index}].endpoint is required")

    timeout_seconds = float(raw.get("timeout_seconds", 15.0))
    if timeout_seconds <= 0:
        raise ValueError(f"providers[{index}].timeout_seconds must be > 0")

    priority = int(raw.get("priority", index + 1))
    max_tokens = int(raw.get("max_tokens", 1024))
    if max_tokens <= 0:
        raise ValueError(f"providers[{index}].max_tokens must be > 0")

    temperature = float(raw.get("temperature", 0.2))
    cost_in = float(raw.get("cost_per_1m_input_tokens", 0.0))
    cost_out = float(raw.get("cost_per_1m_output_tokens", 0.0))
    if cost_in < 0 or cost_out < 0:
        raise ValueError(f"providers[{index}] token costs must be >= 0")

    initial_latency_ms = float(raw.get("initial_latency_ms", 250.0))
    if initial_latency_ms < 0:
        raise ValueError(f"providers[{index}].initial_latency_ms must be >= 0")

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
        cost_per_1m_input_tokens=cost_in,
        cost_per_1m_output_tokens=cost_out,
        initial_latency_ms=initial_latency_ms,
        headers=headers,
    )


def load_config_from_dict(data: dict[str, Any]) -> RouterConfig:
    """Validate and construct a RouterConfig from a parsed dictionary."""
    if not isinstance(data, dict):
        raise ValueError("Router config root must be a mapping")

    router_meta = data.get("router") or {}
    if not isinstance(router_meta, dict):
        raise ValueError("'router' section must be a mapping")

    strategy = RoutingStrategy.parse(router_meta.get("strategy", "priority"))
    ewma_alpha = float(router_meta.get("ewma_alpha", 0.3))
    if not (0.0 < ewma_alpha <= 1.0):
        raise ValueError("router.ewma_alpha must be in (0.0, 1.0]")

    raw_budgets = router_meta.get("budgets") or data.get("budgets") or {}
    if not isinstance(raw_budgets, dict):
        raise ValueError("'budgets' must be a mapping of scope -> max USD")
    budgets: dict[str, float] = {}
    for scope_key, raw_limit in raw_budgets.items():
        limit = float(raw_limit)
        if limit < 0:
            raise ValueError(f"budget[{scope_key!r}] must be >= 0")
        budgets[str(scope_key)] = limit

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
    jitter_ratio = float(raw_retry.get("jitter_ratio", 0.2))
    if not (0.0 <= jitter_ratio <= 1.0):
        raise ValueError("retry.jitter_ratio must be in [0.0, 1.0]")
    retry = RetryPolicy(
        max_retries=max(0, int(raw_retry.get("max_retries", 1))),
        base_delay_ms=max(0, int(raw_retry.get("base_delay_ms", 200))),
        max_delay_ms=max(0, int(raw_retry.get("max_delay_ms", 2000))),
        backoff_multiplier=max(1.0, float(raw_retry.get("backoff_multiplier", 2.0))),
        jitter_ratio=jitter_ratio,
        retry_on_status=retry_statuses,
    )

    raw_cb = data.get("circuit_breaker") or {}
    if not isinstance(raw_cb, dict):
        raise ValueError("'circuit_breaker' section must be a mapping")
    failure_threshold = int(raw_cb.get("failure_threshold", 3))
    failure_rate_threshold = float(raw_cb.get("failure_rate_threshold", 0.5))
    min_samples_for_rate = int(raw_cb.get("min_samples_for_rate", 5))
    window_size = int(raw_cb.get("window_size", 20))
    cooldown_seconds = float(raw_cb.get("cooldown_seconds", 30.0))
    half_open_max_calls = int(raw_cb.get("half_open_max_calls", 1))
    half_open_success_threshold = int(raw_cb.get("half_open_success_threshold", 1))
    if failure_threshold < 1:
        raise ValueError("circuit_breaker.failure_threshold must be >= 1")
    if not (0.0 < failure_rate_threshold <= 1.0):
        raise ValueError("circuit_breaker.failure_rate_threshold must be in (0.0, 1.0]")
    if min_samples_for_rate < 1:
        raise ValueError("circuit_breaker.min_samples_for_rate must be >= 1")
    if window_size < 1:
        raise ValueError("circuit_breaker.window_size must be >= 1")
    if cooldown_seconds < 0:
        raise ValueError("circuit_breaker.cooldown_seconds must be >= 0")
    if half_open_max_calls < 1:
        raise ValueError("circuit_breaker.half_open_max_calls must be >= 1")
    if half_open_success_threshold < 1:
        raise ValueError("circuit_breaker.half_open_success_threshold must be >= 1")
    circuit_breaker = CircuitBreakerConfig(
        failure_threshold=failure_threshold,
        failure_rate_threshold=failure_rate_threshold,
        min_samples_for_rate=min_samples_for_rate,
        window_size=window_size,
        cooldown_seconds=cooldown_seconds,
        half_open_max_calls=half_open_max_calls,
        half_open_success_threshold=half_open_success_threshold,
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
        strategy=strategy,
        ewma_alpha=ewma_alpha,
        budgets=budgets,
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
