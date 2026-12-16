import os
import tempfile
import unittest
from pathlib import Path

from fallback_router.config import load_config, load_config_from_dict
from fallback_router.yaml_loader import YAMLParseError, parse_yaml


class TestYamlLoaderAndConfig(unittest.TestCase):
    def test_parse_yaml_nested_lists_scalars_and_env_interpolation(self) -> None:
        old_val = os.environ.get("TEST_CUSTOM_ENDPOINT")
        os.environ["TEST_CUSTOM_ENDPOINT"] = "http://localhost:9999/v1/chat/completions"
        try:
            doc = """
            # Router comment
            router:
              name: custom-router
            retry:
              max_retries: 2
              backoff_multiplier: 1.5
              retry_on_status: [429, 503]
            providers:
              - name: claude-primary
                kind: claude
                priority: 2
                enabled: true
                model: claude-sonnet-4-5
                endpoint: https://api.anthropic.com/v1/messages
                headers: {x-env: prod, x-tier: "tier-1"}
              - name: local-fallback
                kind: local
                priority: 1
                enabled: true
                model: llama3.2
                endpoint: "${TEST_CUSTOM_ENDPOINT}"
                api_key: "${UNSET_VAR:-default-key}"
            """
            # Dedent cleanly
            lines = [line[12:] if line.startswith("            ") else line for line in doc.splitlines()]
            parsed = parse_yaml("\n".join(lines))
            cfg = load_config_from_dict(parsed)

            self.assertEqual(cfg.name, "custom-router")
            self.assertEqual(cfg.retry.max_retries, 2)
            self.assertEqual(cfg.retry.backoff_multiplier, 1.5)
            self.assertEqual(cfg.retry.retry_on_status, (429, 503))
            # Sorted by ascending priority
            self.assertEqual([p.name for p in cfg.providers], ["local-fallback", "claude-primary"])
            self.assertEqual(
                cfg.providers[0].endpoint, "http://localhost:9999/v1/chat/completions"
            )
            self.assertEqual(cfg.providers[0].resolve_api_key(), "default-key")
            self.assertEqual(cfg.providers[1].headers, {"x-env": "prod", "x-tier": "tier-1"})
        finally:
            if old_val is None:
                os.environ.pop("TEST_CUSTOM_ENDPOINT", None)
            else:
                os.environ["TEST_CUSTOM_ENDPOINT"] = old_val

    def test_load_repo_router_yaml(self) -> None:
        repo_yaml = Path(__file__).resolve().parent.parent / "router.yaml"
        cfg = load_config(repo_yaml)
        self.assertEqual(cfg.name, "enterprise-multi-model-router")
        self.assertEqual(len(cfg.providers), 3)
        self.assertEqual([p.kind for p in cfg.providers], ["claude", "gemini", "local"])

    def test_yaml_rejects_tabs(self) -> None:
        with self.assertRaises(YAMLParseError):
            parse_yaml("router:\n\tname: bad")

    def test_config_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            load_config_from_dict({"providers": []})

        with self.assertRaises(ValueError):
            load_config_from_dict(
                {
                    "providers": [
                        {
                            "name": "dup",
                            "kind": "claude",
                            "model": "m1",
                            "endpoint": "https://example.com",
                        },
                        {
                            "name": "dup",
                            "kind": "gemini",
                            "model": "m2",
                            "endpoint": "https://example.com",
                        },
                    ]
                }
            )

        with self.assertRaises(ValueError):
            load_config_from_dict(
                {
                    "providers": [
                        {
                            "name": "bad-kind",
                            "kind": "unknown_vendor",
                            "model": "m1",
                            "endpoint": "https://example.com",
                        }
                    ]
                }
            )

    def test_load_json_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "router.json"
            cfg_path.write_text(
                '{"providers": [{"name": "local-1", "kind": "local", "model": "qwen", "endpoint": "http://localhost:11434/v1/chat/completions"}]}',
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.providers[0].name, "local-1")


if __name__ == "__main__":
    unittest.main()
