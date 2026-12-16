import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from fallback_router.cli import main as cli_main
from fallback_router.config import load_config
from fallback_router.providers import SimulatedTransport
from fallback_router.router import FallbackRouter
from fallback_router.server import create_http_server


class TestServerAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.config_path = Path(__file__).resolve().parent.parent / "router.yaml"
        self.cfg = load_config(self.config_path)

    def test_http_server_health_metrics_and_failover_completion(self) -> None:
        router = FallbackRouter(
            self.cfg,
            transport=SimulatedTransport(fail_providers={"claude"}),
            sleep_fn=lambda _: None,
        )
        server = create_http_server(router, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            # POST /v1/chat/completions
            req = urllib.request.Request(
                url=f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(
                    {"messages": [{"role": "user", "content": "Test gateway"}]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Router-Provider"), "gemini-secondary")
                self.assertEqual(resp.headers.get("X-Router-Fallback"), "true")
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["object"], "chat.completion")
                self.assertEqual(body["router_metadata"]["used_provider"], "gemini-secondary")

            # GET /health
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["metrics"]["fallback_activations"], 1)

            # GET /metrics
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                metrics = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(metrics["total_successes"], 1)

            # Bad request returns 400
            bad_req = urllib.request.Request(
                url=f"http://127.0.0.1:{port}/v1/chat/completions",
                data=b'{"messages": []}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(err_ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_validate_status_and_route(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["validate", "--config", str(self.config_path)])
        self.assertEqual(code, 0)
        self.assertIn("Valid config", buf.getvalue())

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["status", "--config", str(self.config_path), "--json"])
        self.assertEqual(code, 0)
        status_data = json.loads(buf.getvalue())
        self.assertEqual(len(status_data["providers"]), 3)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(
                [
                    "route",
                    "--config",
                    str(self.config_path),
                    "--prompt",
                    "Test failover",
                    "--simulate-fail",
                    "claude,gemini",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        route_data = json.loads(buf.getvalue())
        self.assertEqual(route_data["used_provider"], "local-ollama-fallback")
        self.assertTrue(route_data["fallback_used"])


if __name__ == "__main__":
    unittest.main()
