# Changelog

All notable changes to **multi-model-fallback-router** are documented in this file.

## [1.0.0] - 2026-12-24 (`update`)

### Added
- **Production Circuit Breaker**: Upgraded `CircuitBreaker` with sliding-window failure-rate tripping (`failure_rate_threshold`, `min_samples_for_rate`, `window_size`), consecutive-error tripping, configurable half-open probe budget (`half_open_max_calls`) and recovery threshold (`half_open_success_threshold`), plus **exponential backoff with symmetric jitter** (`jitter_ratio`) on `429`, `500`, `502`, `503`, `504`, and timeouts.
- **Multi-Provider Fleet**: Added first-class adapters for **DeepSeek**, **OpenRouter**, **OpenAI**, **Ollama**, and an **offline deterministic Mock provider (`kind: mock`)** alongside Claude, Gemini, and Local OpenAI-compatible gateways, plus a 6-provider `router.production.yaml`.
- **Latency-Aware & Cost-Aware Routing Policies**: Implemented `priority`, `lowest-cost`, `lowest-latency` (with per-provider **EWMA latency tracking**), and `budget-capped` (`BudgetExceededError` / `$0` fallback) routing strategies.
- **FinOps Cost & Token Attribution**: Added thread-safe `FinOpsLedger` attributing tokens and USD spend across `provider`, `role`, and `feature` tags with configurable `global`, `role:<name>`, and `feature:<name>` USD budget caps.
- **Async Python SDK & Connection Pooling**: Added `AsyncFallbackRouter`, `AsyncRouterClient`, `HttpxPooledTransport` (persistent `httpx.AsyncClient` connection pooling), and `SimulatedAsyncTransport`.
- **Async FastAPI OpenAI-Compatible Gateway & Prometheus Metrics**: Upgraded `create_fastapi_app` with `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/router/status`, `/metrics` (Prometheus text exposition `0.0.4`), and `/metrics/json`.
- **Chaos & Integration Test Suite**: Expanded test suite to 25 tests covering full 429/503/timeout/500/502 chaos cascades, failure-rate circuit breaking, jittered backoff, EWMA latency preference, budget capping, FinOps attribution, pooled httpx async SDK, deterministic mock, and FastAPI integration.
- **CI Upgrade**: Updated `.github/workflows/ci.yml` to run `ruff check`, YAML config validation, and `pytest -v` across Python 3.11 and 3.13.

## [0.1.1] - 2026-12-19 (`update`)

### Added
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `unittest` on Python 3.11 and 3.13.
- CI status, update (`2026-12-19`), and MIT license badges in `README.md`.
- Repository `update` label and topic metadata for automated maintenance tracking.

### Verified
- All unit tests pass cleanly with `python -m unittest discover -s tests -v`.

## [0.1.0] - Jumat, 11 Desember 2026 (19.47 WIB)

### Added
- Initial MVP implementation for **Multi-Model Fallback Router (Claude / Gemini / Local LLM)**.
