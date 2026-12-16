"""Multi-Model Fallback Router (Claude / Gemini / Local LLM).

A lightweight, YAML-configured failover router implemented with the Python
standard library so it runs with zero external runtime dependencies.
"""

from .circuit_breaker import CircuitBreaker, CircuitBreakerRegistry, CircuitState
from .config import (
    CircuitBreakerConfig,
    ProviderConfig,
    RetryPolicy,
    RouterConfig,
    ServerConfig,
    load_config,
    load_config_from_dict,
)
from .providers import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ProviderError,
    SimulatedTransport,
)
from .router import AllProvidersFailedError, FallbackRouter, RouteAttempt, RouteResult
from .yaml_loader import YAMLParseError, parse_yaml

__all__ = [
    "AllProvidersFailedError",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerRegistry",
    "CircuitState",
    "FallbackRouter",
    "ProviderConfig",
    "ProviderError",
    "RetryPolicy",
    "RouteAttempt",
    "RouteResult",
    "RouterConfig",
    "ServerConfig",
    "SimulatedTransport",
    "YAMLParseError",
    "load_config",
    "load_config_from_dict",
    "parse_yaml",
]
