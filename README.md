# Multi-Model Fallback Router

[![CI](https://github.com/nazaa-arch/multi-model-fallback-router/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/multi-model-fallback-router/actions/workflows/ci.yml) ![Release](https://img.shields.io/badge/release-v1.0.0-2ea44f) ![Python](https://img.shields.io/badge/python-3.10%2B-3776ab) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Production-grade, anti-downtime, cost-optimized multi-provider LLM router and OpenAI-compatible async HTTP gateway supporting **DeepSeek**, **Google Gemini**, **OpenRouter**, **OpenAI**, **Anthropic Claude**, **Ollama**, **local OpenAI-compatible gateways**, and an **offline deterministic Mock provider** for zero-key testing.

## Key Production Capabilities

- **Production Circuit Breaker (`CLOSED` / `OPEN` / `HALF-OPEN`)**: Per-provider sliding-window **failure-rate** AND **consecutive-error** tripping, configurable cooldown + `Retry-After` enforcement, bounded half-open probe budgets (`half_open_max_calls`), configurable recovery thresholds (`half_open_success_threshold`), and **exponential backoff with symmetric jitter** on retryable errors (`429`, `500`, `502`, `503`, `504`, timeout).
- **Latency-Aware & Cost-Aware Routing Policies**:
  - `priority`: deterministic tier order.
  - `lowest-cost`: ranks candidates by pre-flight estimated USD cost per request.
  - `lowest-latency`: dynamically prefers the fastest healthy provider via per-provider **EWMA latency tracking** (`ewma_alpha`).
  - `budget-capped`: enforces per-request (`max_cost_usd`) and cumulative `global` / `role:<name>` / `feature:<name>` USD budget caps, gracefully falling back to `$0` local/mock tiers or raising `BudgetExceededError`.
- **Per-Role & Per-Feature FinOps Attribution**: Tracks token usage (`input_tokens`, `output_tokens`) and attributed USD spend across `provider`, `role` (e.g., `planner`, `coder`, `reviewer`), and `feature` (e.g., `chat`, `summarize`, `pr-summary`) tags.
- **OpenAI-Compatible Async FastAPI Gateway + Prometheus Metrics**:
  - `GET /health` — liveness and healthy provider count.
  - `GET /v1/models` — OpenAI-compatible model catalog with circuit state and token pricing.
  - `POST /v1/chat/completions` — OpenAI-compatible completions with `X-Router-Strategy`, `X-Router-Role`, `X-Router-Feature`, and `X-Router-Max-Cost-USD` overrides plus telemetry headers (`X-Router-Provider`, `X-Router-Fallback`, `X-Router-Cost-USD`, `X-Router-Latency-MS`).
  - `GET /v1/router/status` — live circuit breaker snapshots (state, failure rate, window samples, trips), EWMA latency, and FinOps ledger.
  - `GET /metrics` — **Prometheus text exposition (`0.0.4`)** for requests, fallbacks, rate limits, circuit states, EWMA latency, and FinOps cost/tokens.
- **Async Python SDK with Connection Pooling**: `AsyncRouterClient` & `AsyncFallbackRouter` backed by a persistent pooled `httpx.AsyncClient` (`HttpxPooledTransport`), plus a zero-dependency stdlib `FallbackRouter` & `http.server` gateway.
- **Offline Deterministic Mock Provider (`kind: mock`)**: Zero-key, zero-network deterministic provider for CI pipelines, local development, and last-resort graceful degradation.

## Architecture

```text
Client / Agent / OpenAI SDK
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│  FastAPI Async Gateway (/v1/chat/completions, /v1/models, /metrics)│
│  AsyncRouterClient / FallbackRouter                                │
│  1. Policy selector: priority | lowest-cost | lowest-latency |     │
│     budget-capped (EWMA latency + FinOps budget ledger)            │
│  2. Per-provider CircuitBreaker (consecutive + sliding failure %)  │
│  3. Exponential backoff + jitter on 429/5xx/timeout                │
│  4. Pooled httpx.AsyncClient + FinOps attribution (role/feature)   │
└────┬──────────┬───────────┬──────────┬──────────┬──────────┬───────┘
     ▼          ▼           ▼          ▼          ▼          ▼
 DeepSeek    Gemini    OpenRouter   OpenAI     Ollama   Offline Mock
```

## Quick Start

### Install

Core CLI and sync router require zero external dependencies (Python 3.10+ stdlib). For the async pooled SDK and FastAPI gateway:

```bash
pip install -e ".[fastapi]"
# Development + test suite
pip install -e ".[dev]"
```

### 1. Validate Configuration

```bash
python -m fallback_router validate --config router.yaml
python -m fallback_router validate --config router.production.yaml
python -m fallback_router status --config router.production.yaml
```

### 2. CLI Routing with Policies & Chaos Simulation

```bash
python -m fallback_router route \
  --config router.production.yaml \
  --prompt "Summarize today's deployment checklist" \
  --strategy lowest-cost \
  --role reviewer \
  --feature deploy-summary \
  --simulate-fail deepseek,gemini \
  --json
```

### 3. Async Python SDK (Pooled `httpx.AsyncClient`)

```python
import asyncio
from fallback_router import AsyncRouterClient, load_config

async def main() -> None:
    cfg = load_config("router.production.yaml")
    async with AsyncRouterClient(cfg) as client:
        res = await client.complete(
            "Explain circuit breakers in one sentence.",
            strategy="lowest-latency",
            role="coder",
            feature="docs",
        )
        print(res.used_provider, res.cost_usd, res.response.content)
        print(client.finops_report())

asyncio.run(main())
```

### 4. Run the Async FastAPI Gateway

```python
from fallback_router import load_config
from fallback_router.fastapi_app import create_fastapi_app

app = create_fastapi_app(load_config("router.production.yaml"))
# Run with: uvicorn my_gateway:app --host 0.0.0.0 --port 8080
```

Query endpoints:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/router/status
curl -s http://127.0.0.1:8080/metrics

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Router-Strategy: budget-capped" \
  -H "X-Router-Role: planner" \
  -H "X-Router-Feature: roadmap" \
  -d '{"messages": [{"role": "user", "content": "Draft Q4 migration steps."}]}'
```

## Running Tests & Linting

```bash
ruff check fallback_router tests
pytest -v
```

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).
