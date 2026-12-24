"""Command-line interface for Multi-Model Fallback Router."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .config import load_config
from .providers import ChatRequest, SimulatedTransport, urllib_transport
from .router import AllProvidersFailedError, FallbackRouter
from .server import create_http_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fallback_router",
        description=(
            "Production multi-model fallback router "
            "(DeepSeek / Gemini / OpenRouter / OpenAI / Claude / Ollama / Local / Mock)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="Validate a router YAML/JSON config file.")
    p_validate.add_argument("--config", default="router.yaml", help="Path to router.yaml")

    p_status = sub.add_parser("status", help="Show provider priority chain and config summary.")
    p_status.add_argument("--config", default="router.yaml", help="Path to router.yaml")
    p_status.add_argument("--json", action="store_true", help="Output as JSON")

    p_route = sub.add_parser("route", help="Send a prompt through the fallback router.")
    p_route.add_argument("--config", default="router.yaml", help="Path to router.yaml")
    p_route.add_argument("--prompt", required=True, help="User prompt to route")
    p_route.add_argument("--system", default=None, help="Optional system instruction")
    p_route.add_argument(
        "--strategy",
        default=None,
        help="Routing strategy override (priority, lowest-cost, lowest-latency, budget-capped)",
    )
    p_route.add_argument("--role", default=None, help="FinOps role tag (e.g. planner, coder)")
    p_route.add_argument("--feature", default=None, help="FinOps feature tag (e.g. chat, summary)")
    p_route.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Per-request maximum estimated USD cost for budget-capped strategy",
    )
    p_route.add_argument(
        "--dry-run",
        action="store_true",
        help="Use offline simulated transport instead of calling external APIs",
    )
    p_route.add_argument(
        "--simulate-fail",
        default="",
        help="Comma-separated provider names/kinds to fail in simulated mode (e.g. claude,gemini)",
    )
    p_route.add_argument("--json", action="store_true", help="Output full trace as JSON")

    p_serve = sub.add_parser("serve", help="Start the OpenAI-compatible HTTP gateway server.")
    p_serve.add_argument("--config", default="router.yaml", help="Path to router.yaml")
    p_serve.add_argument("--host", default=None, help="Bind host (overrides config)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (overrides config)")
    p_serve.add_argument(
        "--dry-run",
        action="store_true",
        help="Serve simulated responses offline (useful for local UI/testing)",
    )
    p_serve.add_argument(
        "--simulate-fail",
        default="",
        help="Comma-separated provider names/kinds to fail when --dry-run is active",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    try:
        config = load_config(config_path)
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.command == "validate":
        enabled = [p.name for p in config.providers if p.enabled]
        print(
            f"Valid config '{config.name}' (strategy={config.strategy.value}): "
            f"{len(config.providers)} providers ({len(enabled)} enabled: {', '.join(enabled)})"
        )
        return 0

    if args.command == "status":
        router = FallbackRouter(config)
        status = router.health_status()
        if args.json:
            print(json.dumps(status, indent=2))
        else:
            print(f"Router: {status['router']} (strategy={status['strategy']})")
            for p in status["providers"]:
                state = "enabled" if p["enabled"] else "disabled"
                print(
                    f"  [{p['priority']}] {p['name']} ({p['kind']} / {p['model']}) "
                    f"- {state}, circuit={p['circuit_state']}, "
                    f"ewma={p['ewma_latency_ms']}ms"
                )
        return 0

    if args.command == "route":
        fail_set = {item.strip() for item in args.simulate_fail.split(",") if item.strip()}
        use_sim = args.dry_run or bool(fail_set)
        transport = SimulatedTransport(fail_set) if use_sim else urllib_transport
        router = FallbackRouter(config, transport=transport)
        req = ChatRequest.from_prompt(
            prompt=args.prompt,
            system=args.system,
            role=args.role,
            feature=args.feature,
            strategy=args.strategy,
            max_cost_usd=args.max_cost_usd,
        )
        try:
            result = router.route(req)
        except AllProvidersFailedError as exc:
            if args.json:
                print(
                    json.dumps(
                        {
                            "error": str(exc),
                            "attempts": [
                                {
                                    "provider": a.provider,
                                    "attempt_number": a.attempt_number,
                                    "status": a.status,
                                    "status_code": a.status_code,
                                    "error": a.error,
                                }
                                for a in exc.attempts
                            ],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Routing failed: {exc}", file=sys.stderr)
            return 1

        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(f"Provider : {result.used_provider} ({result.used_model})")
            print(f"Strategy : {result.strategy_used}")
            print(f"Fallback : {'yes' if result.fallback_used else 'no'}")
            print(f"Cost USD : ${result.cost_usd:.8f} (role={result.role}, feature={result.feature})")
            print(f"Attempts : {len(result.attempts)}")
            for a in result.attempts:
                detail = f" ({a.error})" if a.error else ""
                print(f"  - {a.provider}#{a.attempt_number}: {a.status}{detail}")
            print(f"Response : {result.response.content}")
        return 0

    if args.command == "serve":
        fail_set = {item.strip() for item in args.simulate_fail.split(",") if item.strip()}
        use_sim = args.dry_run or bool(fail_set)
        transport = SimulatedTransport(fail_set) if use_sim else urllib_transport
        router = FallbackRouter(config, transport=transport)
        server = create_http_server(router, host=args.host, port=args.port)
        host, port = server.server_address
        print(
            f"Serving '{config.name}' on http://{host}:{port} "
            f"(mode={'simulated' if use_sim else 'live'})"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
