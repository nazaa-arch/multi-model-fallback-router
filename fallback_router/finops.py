"""FinOps cost/token attribution ledger and Prometheus metrics exposition."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any


@dataclass
class FinOpsEntry:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def record(self, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        self.requests += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.cost_usd += max(0.0, float(cost_usd))

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "cost_usd": round(self.cost_usd, 8),
        }


class FinOpsLedger:
    """Thread-safe FinOps cost & token tracker segmented by provider, role, and feature."""

    def __init__(self, budgets: dict[str, float] | None = None) -> None:
        self._lock = threading.Lock()
        self._budgets: dict[str, float] = dict(budgets or {})
        self._total = FinOpsEntry()
        self._by_provider: dict[str, FinOpsEntry] = {}
        self._by_role: dict[str, FinOpsEntry] = {}
        self._by_feature: dict[str, FinOpsEntry] = {}

    def record(
        self,
        provider: str,
        role: str,
        feature: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> None:
        role_key = role or "default"
        feature_key = feature or "default"
        with self._lock:
            self._total.record(input_tokens, output_tokens, cost_usd)
            self._by_provider.setdefault(provider, FinOpsEntry()).record(
                input_tokens, output_tokens, cost_usd
            )
            self._by_role.setdefault(role_key, FinOpsEntry()).record(
                input_tokens, output_tokens, cost_usd
            )
            self._by_feature.setdefault(feature_key, FinOpsEntry()).record(
                input_tokens, output_tokens, cost_usd
            )

    def remaining_budget(
        self,
        role: str | None = None,
        feature: str | None = None,
    ) -> float | None:
        """Return the tightest remaining USD budget across global, role, and feature scopes."""
        with self._lock:
            candidates: list[float] = []
            if "global" in self._budgets:
                candidates.append(max(0.0, self._budgets["global"] - self._total.cost_usd))
            role_key = role or "default"
            if f"role:{role_key}" in self._budgets:
                spent = self._by_role.get(role_key, FinOpsEntry()).cost_usd
                candidates.append(max(0.0, self._budgets[f"role:{role_key}"] - spent))
            feature_key = feature or "default"
            if f"feature:{feature_key}" in self._budgets:
                spent = self._by_feature.get(feature_key, FinOpsEntry()).cost_usd
                candidates.append(max(0.0, self._budgets[f"feature:{feature_key}"] - spent))
            return min(candidates) if candidates else None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total": self._total.to_dict(),
                "budgets_usd": dict(self._budgets),
                "by_provider": {k: v.to_dict() for k, v in self._by_provider.items()},
                "by_role": {k: v.to_dict() for k, v in self._by_role.items()},
                "by_feature": {k: v.to_dict() for k, v in self._by_feature.items()},
            }


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_prometheus_metrics(status: dict[str, Any]) -> str:
    """Render router health, circuit breaker, EWMA latency, and FinOps data as Prometheus text."""
    metrics = status.get("metrics") or {}
    finops = status.get("finops") or metrics.get("finops") or {}
    providers = status.get("providers") or []
    provider_metrics = metrics.get("providers") or {}

    lines: list[str] = [
        "# HELP router_requests_total Total routing requests received.",
        "# TYPE router_requests_total counter",
        f"router_requests_total {metrics.get('total_requests', 0)}",
        "# HELP router_successes_total Total routing requests succeeded.",
        "# TYPE router_successes_total counter",
        f"router_successes_total {metrics.get('total_successes', 0)}",
        "# HELP router_failures_total Total routing requests where all providers failed.",
        "# TYPE router_failures_total counter",
        f"router_failures_total {metrics.get('total_failures', 0)}",
        "# HELP router_fallback_activations_total Total requests served by a fallback provider.",
        "# TYPE router_fallback_activations_total counter",
        f"router_fallback_activations_total {metrics.get('fallback_activations', 0)}",
        "# HELP router_provider_requests_total Provider attempt counts by outcome.",
        "# TYPE router_provider_requests_total counter",
    ]

    for p in providers:
        name = _prom_escape(str(p["name"]))
        kind = _prom_escape(str(p["kind"]))
        model = _prom_escape(str(p["model"]))
        pstats = provider_metrics.get(p["name"]) or {}
        lines.append(
            f'router_provider_requests_total{{provider="{name}",kind="{kind}",model="{model}",outcome="success"}} '
            f"{pstats.get('successes', 0)}"
        )
        lines.append(
            f'router_provider_requests_total{{provider="{name}",kind="{kind}",model="{model}",outcome="failure"}} '
            f"{pstats.get('failures', 0)}"
        )
        lines.append(
            f'router_provider_requests_total{{provider="{name}",kind="{kind}",model="{model}",outcome="circuit_skip"}} '
            f"{pstats.get('circuit_skips', 0)}"
        )

    lines.extend(
        [
            "# HELP router_provider_rate_limits_total Rate limit responses per provider.",
            "# TYPE router_provider_rate_limits_total counter",
        ]
    )
    for p in providers:
        name = _prom_escape(str(p["name"]))
        pstats = provider_metrics.get(p["name"]) or {}
        lines.append(
            f'router_provider_rate_limits_total{{provider="{name}"}} {pstats.get("rate_limits", 0)}'
        )

    state_map = {"closed": 0, "half_open": 1, "open": 2}
    lines.extend(
        [
            "# HELP router_provider_circuit_state Circuit breaker state (0=closed, 1=half_open, 2=open).",
            "# TYPE router_provider_circuit_state gauge",
        ]
    )
    for p in providers:
        name = _prom_escape(str(p["name"]))
        state_val = state_map.get(str(p.get("circuit_state", "closed")), 0)
        lines.append(f'router_provider_circuit_state{{provider="{name}"}} {state_val}')

    lines.extend(
        [
            "# HELP router_provider_circuit_trips_total Total circuit breaker trips per provider.",
            "# TYPE router_provider_circuit_trips_total counter",
        ]
    )
    for p in providers:
        name = _prom_escape(str(p["name"]))
        lines.append(
            f'router_provider_circuit_trips_total{{provider="{name}"}} {p.get("total_trips", 0)}'
        )

    lines.extend(
        [
            "# HELP router_provider_failure_rate Sliding window failure rate per provider.",
            "# TYPE router_provider_failure_rate gauge",
        ]
    )
    for p in providers:
        name = _prom_escape(str(p["name"]))
        lines.append(
            f'router_provider_failure_rate{{provider="{name}"}} {p.get("failure_rate", 0.0)}'
        )

    lines.extend(
        [
            "# HELP router_provider_ewma_latency_ms Exponentially weighted moving average latency in ms.",
            "# TYPE router_provider_ewma_latency_ms gauge",
        ]
    )
    for p in providers:
        name = _prom_escape(str(p["name"]))
        pstats = provider_metrics.get(p["name"]) or {}
        lines.append(
            f'router_provider_ewma_latency_ms{{provider="{name}"}} {pstats.get("ewma_latency_ms", 0.0)}'
        )

    lines.extend(
        [
            "# HELP router_finops_cost_usd_total Cumulative attributed LLM cost in USD.",
            "# TYPE router_finops_cost_usd_total counter",
        ]
    )
    total_finops = finops.get("total") or {}
    lines.append(
        f'router_finops_cost_usd_total{{scope="global",label="all"}} {total_finops.get("cost_usd", 0.0)}'
    )
    for scope_key, scope_name in (
        ("by_provider", "provider"),
        ("by_role", "role"),
        ("by_feature", "feature"),
    ):
        for label, entry in (finops.get(scope_key) or {}).items():
            esc = _prom_escape(str(label))
            lines.append(
                f'router_finops_cost_usd_total{{scope="{scope_name}",label="{esc}"}} '
                f"{entry.get('cost_usd', 0.0)}"
            )

    lines.extend(
        [
            "# HELP router_finops_tokens_total Cumulative attributed LLM tokens.",
            "# TYPE router_finops_tokens_total counter",
        ]
    )
    for scope_key, scope_name in (
        ("by_provider", "provider"),
        ("by_role", "role"),
        ("by_feature", "feature"),
    ):
        for label, entry in (finops.get(scope_key) or {}).items():
            esc = _prom_escape(str(label))
            lines.append(
                f'router_finops_tokens_total{{scope="{scope_name}",label="{esc}",direction="input"}} '
                f"{entry.get('input_tokens', 0)}"
            )
            lines.append(
                f'router_finops_tokens_total{{scope="{scope_name}",label="{esc}",direction="output"}} '
                f"{entry.get('output_tokens', 0)}"
            )

    return "\n".join(lines) + "\n"
