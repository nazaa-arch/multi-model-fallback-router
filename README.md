# Multi-Model Fallback Router (Claude / Gemini / Local LLM)

[![CI](https://github.com/nazaa-arch/multi-model-fallback-router/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/multi-model-fallback-router/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A lightweight, YAML-configured multi-model fallback router that fails over seamlessly across **Anthropic Claude**, **Google Gemini**, and **local LLM gateways** (Ollama, vLLM, LM Studio, llama.cpp). Built to eliminate single-vendor quota bottlenecks, HTTP `429` rate limits, and upstream outages with zero required external Python dependencies.

## Purpose & Key Features

Relying on a single LLM provider leaves production agents vulnerable to rate-limit spikes, regional outages, and sudden token quota exhaustion. This starter repository provides:

- **YAML-Driven Priority Chain (`router.yaml`)**: Define ordered provider tiers, timeouts, retry policies, circuit breaker thresholds, and `${ENV_VAR:-default}` endpoint/key interpolation with a built-in zero-dependency YAML parser.
- **Automatic Multi-Vendor Failover**: Translates a unified chat request into native **Claude Messages API**, **Gemini `generateContent`**, and **OpenAI-compatible Local LLM** payloads.
- **Retries + Exponential Backoff + `Retry-After` Respect**: Automatically retries transient `429` and `5xx` responses before failing over to the next tier.
- **Thread-Safe Circuit Breaker**: Tracks consecutive failures (`closed` -> `open` -> `half_open`), isolates tripped providers during cooldown, and recovers automatically via probe requests.
- **OpenAI-Compatible HTTP Gateway & Optional FastAPI Adapter**: Includes a zero-dependency `http.server` gateway (`POST /v1/chat/completions`, `GET /health`, `GET /metrics`) plus an optional FastAPI ASGI wrapper (`fallback_router/fastapi_app.py`).
- **TypeScript / Next.js Control Plane Starter**: Includes `src/lib/router.ts` and `src/app/page.tsx` mirroring the router and circuit breaker logic with an interactive failover simulator UI.

## Architecture

```text
Client / Agent Request
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                 FallbackRouter Engine                    │
│  1. Load priority chain & retry policy from router.yaml  │
│  2. Check per-provider CircuitBreaker state              │
│  3. Retry transient errors (429/5xx/timeout) w/ backoff  │
│  4. Fail over automatically to next enabled tier         │
└───────┬───────────────────────┬───────────────────────┬──┘
        │ Priority 1            │ Priority 2            │ Priority 3
        ▼                       ▼                       ▼
┌───────────────┐       ┌───────────────┐       ┌──────────────────────┐
│ ClaudeAdapter │       │ GeminiAdapter │       │   LocalLLMAdapter    │
│ Anthropic API │       │  Gemini API   │       │ Ollama / vLLM / etc. │
└───────────────┘       └───────────────┘       └──────────────────────┘
```

## Project Structure

```text
multi-model-fallback-router/
├── fallback_router/
│   ├── __init__.py          # Public package exports
│   ├── __main__.py          # `python -m fallback_router` entrypoint
│   ├── yaml_loader.py       # Zero-dependency YAML subset parser & env interpolation
│   ├── config.py            # Dataclass schema & strict validation
│   ├── circuit_breaker.py   # Thread-safe closed/open/half_open circuit breaker
│   ├── providers.py         # Claude, Gemini, Local LLM adapters + SimulatedTransport
│   ├── router.py            # FallbackRouter engine & RouterMetrics
│   ├── server.py            # Zero-dependency OpenAI-compatible HTTP server
│   ├── fastapi_app.py       # Optional FastAPI ASGI app factory
│   └── cli.py               # CLI: validate, status, route, serve
├── src/
│   ├── lib/
│   │   ├── types.ts         # Shared TypeScript router types
│   │   └── router.ts        # TypeScript FallbackRouter & CircuitBreaker
│   └── app/
│       ├── layout.tsx       # Next.js root layout
│       ├── globals.css      # Dashboard theme styles
│       └── page.tsx         # Interactive failover simulator UI
├── tests/                   # Python unittest suite
├── router.yaml              # Sample multi-tier configuration
├── pyproject.toml           # Python packaging metadata
├── package.json             # Next.js / TypeScript starter manifest
└── tsconfig.json            # TypeScript compiler config
```

## Quick Start (Python — Zero Dependencies)

Python 3.10+ standard library is all you need to run the CLI, HTTP gateway, and tests.

### 1. Validate `router.yaml`

```bash
python -m fallback_router validate --config router.yaml
python -m fallback_router status --config router.yaml
```

### 2. Simulate Multi-Tier Failover Offline (`--dry-run` / `--simulate-fail`)

Simulate Claude hitting HTTP `429` and Gemini returning HTTP `503` so the router automatically fails over to the local Ollama gateway:

```bash
python -m fallback_router route \
  --config router.yaml \
  --prompt "Summarize today's deployment checklist" \
  --simulate-fail claude,gemini
```

Add `--json` for full attempt telemetry:

```bash
python -m fallback_router route \
  --config router.yaml \
  --prompt "Health probe" \
  --simulate-fail claude \
  --json
```

### 3. Run Against Live Providers

Export your API keys (and optionally override `LOCAL_LLM_ENDPOINT`) and run without `--dry-run`:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export GEMINI_API_KEY="AIza..."
export LOCAL_LLM_ENDPOINT="http://127.0.0.1:11434/v1/chat/completions"

python -m fallback_router route --config router.yaml --prompt "Hello from fallback router"
```

### 4. Start the OpenAI-Compatible HTTP Gateway

```bash
python -m fallback_router serve --config router.yaml --port 8080
```

Test with `curl`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explain circuit breakers in 1 sentence."}]}'
```

Inspect health and telemetry:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/metrics
```

### Optional FastAPI Deployment

If you prefer ASGI with FastAPI & Uvicorn:

```bash
pip install -e ".[fastapi]"
```

```python
from fallback_router import FallbackRouter, load_config
from fallback_router.fastapi_app import create_fastapi_app

app = create_fastapi_app(FallbackRouter(load_config("router.yaml")))
```

## TypeScript / Next.js Dashboard Starter

To run the interactive failover simulator dashboard:

```bash
npm install
npm run dev
```

Open `http://localhost:3000` to toggle simulated outages (`429` / `503`) per provider and inspect circuit breaker trips and attempt traces.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).
