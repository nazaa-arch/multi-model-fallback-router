"""Multi-Model Fallback Router — Production anti-downtime, cost-optimized LLM routing.

Supports DeepSeek, Gemini, OpenRouter, OpenAI, Claude, Ollama, Local, and offline
deterministic Mock providers with circuit breaking, EWMA latency tracking, FinOps
cost attribution, an async Python SDK, and an OpenAI-compatible FastAPI gateway.
"""

from .async_router import (
    AsyncFallbackRouter,
    AsyncRouterClient,
    HttpxPooledTransport,
    SimulatedAsyncTransport,
)
from .circuit_breaker import CircuitBreaker, CircuitBreakerRegistry, CircuitSnapshot, CircuitState
from .config import (
    CircuitBreakerConfig,
    ProviderConfig,
    RetryPolicy,
    RouterConfig,
    RoutingStrategy,
    ServerConfig,
    load_config,
    load_config_from_dict,
)
from .finops import FinOpsEntry, FinOpsLedger, render_prometheus_metrics
from .providers import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ClaudeAdapter,
    DeepSeekAdapter,
    GeminiAdapter,
    LocalLLMAdapter,
    MockAdapter,
    OllamaAdapter,
    OpenAIAdapter,
    OpenRouterAdapter,
    ProviderError,
    SimulatedTransport,
    calculate_usage_cost_usd,
    estimate_request_cost_usd,
)
from .router import (
    AllProvidersFailedError,
    BudgetExceededError,
    FallbackRouter,
    RouteAttempt,
    RouteResult,
    RouterMetrics,
)
from .yaml_loader import YAMLParseError, parse_yaml

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AllProvidersFailedError",
    "AsyncFallbackRouter",
    "AsyncRouterClient",
    "BudgetExceededError",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerRegistry",
    "CircuitSnapshot",
    "CircuitState",
    "ClaudeAdapter",
    "DeepSeekAdapter",
    "FallbackRouter",
    "FinOpsEntry",
    "FinOpsLedger",
    "GeminiAdapter",
    "HttpxPooledTransport",
    "LocalLLMAdapter",
    "MockAdapter",
    "OllamaAdapter",
    "OpenAIAdapter",
    "OpenRouterAdapter",
    "ProviderConfig",
    "ProviderError",
    "RetryPolicy",
    "RouteAttempt",
    "RouteResult",
    "RouterConfig",
    "RouterMetrics",
    "RoutingStrategy",
    "ServerConfig",
    "SimulatedAsyncTransport",
    "SimulatedTransport",
    "YAMLParseError",
    "calculate_usage_cost_usd",
    "estimate_request_cost_usd",
    "load_config",
    "load_config_from_dict",
    "parse_yaml",
    "render_prometheus_metrics",
]
