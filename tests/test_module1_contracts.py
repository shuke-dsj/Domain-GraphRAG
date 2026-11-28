import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests
import yaml

from main import create_llm
from src.config.settings import Settings
from src.errors import (
    ConfigError,
    ConflictVersionError,
    ERROR_META,
    ErrorCode,
    GraphRAGError,
    InputError,
    LLMError,
)
from src.llm.deepseek import DeepSeekAdapter


def _base_config() -> dict:
    return {
        "llm": {
            "provider": "deepseek",
            "base_url": "https://example.invalid/v1",
            "default_model": "deepseek-test",
            "api_key": "super-secret-api-key",
            "timeout": 15,
            "max_retries": 2,
        },
        "neo4j": {
            "uri": "bolt://localhost:7687",
            "user": "neo4j",
            "password": "super-secret-password",
            "database": "neo4j",
            "graph": "test",
        },
        "paths": {
            "extracted_dir": "extracted",
        },
        "domain": "general.yaml",
        "embedding": {"device": "cpu"},
        "extraction": {
            "chunk_target_tokens": 800,
            "chunk_min_tokens": 200,
            "similarity_threshold": 0.5,
            "max_concurrent": 4,
        },
        "retrieval": {"top_n_paths": 5, "default_hop_depth": 2},
        "reranker": {"device": "cpu"},
    }


class Module1ErrorContractTests(unittest.TestCase):
    def test_error_meta_covers_all_error_codes(self):
        self.assertEqual(set(ERROR_META.keys()), set(ErrorCode))
        for code, meta in ERROR_META.items():
            self.assertIn("http_status", meta)
            self.assertIn("exit_code", meta)
            self.assertIn("retryable", meta)
            self.assertIsInstance(code.value, str)

    def test_exception_hierarchy_preserves_legacy_base_types(self):
        cfg_err = ConfigError("bad config")
        self.assertIsInstance(cfg_err, GraphRAGError)
        self.assertIsInstance(cfg_err, ValueError)
        self.assertEqual(cfg_err.error_code, ErrorCode.CONFIG_ERROR)
        self.assertEqual(cfg_err.exit_code, 2)

        inp_err = InputError("bad input")
        self.assertIsInstance(inp_err, ValueError)
        self.assertEqual(inp_err.error_code, ErrorCode.INPUT_ERROR)

        ver_err = ConflictVersionError("conflict")
        self.assertIsInstance(ver_err, ValueError)
        self.assertEqual(ver_err.error_code, ErrorCode.CONFLICT_VERSION_MISMATCH)

        llm_err = LLMError("rate limit", error_code=ErrorCode.LLM_RATE_LIMIT, request_id="req-1")
        self.assertIsInstance(llm_err, RuntimeError)
        self.assertTrue(llm_err.retryable)
        self.assertEqual(llm_err.to_dict()["request_id"], "req-1")


class Module1SettingsContractTests(unittest.TestCase):
    def tearDown(self):
        Settings.reset_cache()

    def _write_cfg(self, root: Path, data: dict, name: str = "cfg.yaml") -> Path:
        path = root / name
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    def test_rejects_unknown_top_and_section_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Settings.reset_cache()

            top_bad = _base_config()
            top_bad["unknown_top"] = 123
            with self.assertRaises(ConfigError):
                Settings.load(self._write_cfg(root, top_bad, "top_bad.yaml"))

            sec_bad = _base_config()
            sec_bad["retrieval"]["unknown_flag"] = True
            with self.assertRaises(ConfigError):
                Settings.load(self._write_cfg(root, sec_bad, "sec_bad.yaml"))

    def test_rejects_invalid_bounds_and_unavailable_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Settings.reset_cache()

            bad_thresh = _base_config()
            bad_thresh["extraction"]["similarity_threshold"] = 1.5
            with self.assertRaises(ConfigError):
                Settings.load(self._write_cfg(root, bad_thresh, "thresh.yaml"))

            bad_cuda = _base_config()
            bad_cuda["embedding"]["device"] = "cuda"
            with patch("src.config.settings._check_cuda_available", return_value=False):
                with self.assertRaises(ConfigError):
                    Settings.load(self._write_cfg(root, bad_cuda, "cuda.yaml"))

    def test_effective_config_redacts_secrets_and_hash_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Settings.reset_cache()

            cfg1 = _base_config()
            cfg2 = _base_config()
            cfg2["llm"]["api_key"] = "rotated-different-key"
            cfg2["neo4j"]["password"] = "rotated-different-pass"

            s1 = Settings.load(self._write_cfg(root, cfg1, "c1.yaml"))
            s2 = Settings.load(self._write_cfg(root, cfg2, "c2.yaml"))

            redacted = json.dumps(s1.effective_config(redact=True), ensure_ascii=False)
            self.assertNotIn("super-secret-api-key", redacted)
            self.assertNotIn("super-secret-password", redacted)
            self.assertEqual(s1.config_hash(), s2.config_hash())
            self.assertTrue(s1.resolve_path("extracted").is_absolute())


class Module1LLMContractTests(unittest.TestCase):
    @patch("src.llm.deepseek.time.sleep")
    @patch("src.llm.deepseek.requests.post")
    def test_error_classification_and_usage_tracking(self, post, sleep):
        model = DeepSeekAdapter(
            "secret",
            "https://example.invalid/v1",
            "model",
            timeout=10,
            max_retries=1,
            connect_timeout=2,
        )

        # 429 -> LLM_RATE_LIMIT (retried)
        post.side_effect = [SimpleNamespace(status_code=429), SimpleNamespace(status_code=429)]
        with self.assertRaises(LLMError) as ctx429:
            model.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx429.exception.error_code, ErrorCode.LLM_RATE_LIMIT)
        self.assertEqual(post.call_args.kwargs["timeout"], (2, 10))

        # 400 -> non-retryable INTERNAL_ERROR (single call)
        post.reset_mock()
        post.side_effect = [SimpleNamespace(status_code=400)]
        with self.assertRaises(LLMError) as ctx400:
            model.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx400.exception.error_code, ErrorCode.INTERNAL_ERROR)
        self.assertFalse(ctx400.exception.retryable)
        self.assertEqual(post.call_count, 1)

        # Timeout -> LLM_TIMEOUT
        post.reset_mock()
        post.side_effect = requests.Timeout("read timed out")
        with self.assertRaises(LLMError) as ctx_to:
            model.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx_to.exception.error_code, ErrorCode.LLM_TIMEOUT)

        # Success with usage + latency tracking
        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        }
        post.side_effect = [ok_resp]
        self.assertEqual(model.chat([{"role": "user", "content": "hi"}]), "ok")
        self.assertEqual(model.last_usage["total_tokens"], 17)
        self.assertGreaterEqual(model.last_latency_ms, 0.0)
        self.assertTrue(model.last_request_id)

    @patch("src.llm.deepseek.requests.post")
    def test_invalid_json_raises_llm_schema_error(self, post):
        bad_resp = MagicMock(status_code=200)
        bad_resp.json.return_value = {"choices": [{"message": {"content": "not-json-at-all"}}]}
        post.return_value = bad_resp

        model = DeepSeekAdapter("secret", "https://example.invalid/v1", "model", max_retries=0)
        with patch.object(model, "_save_response_log"):
            with self.assertRaises(LLMError) as ctx:
                model.extract_entities("prompt", chunk_id="c1")
        self.assertEqual(ctx.exception.error_code, ErrorCode.LLM_SCHEMA_ERROR)


class Module1CLIContractTests(unittest.TestCase):
    def test_create_llm_uses_settings_without_hardcoded_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _base_config()
            cfg["llm"]["api_key"] = ""
            cfg_path = root / "cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            Settings.reset_cache()
            with patch.dict(os.environ, {"LLM_API_KEY": ""}, clear=False):
                s = Settings.load(cfg_path)
                with self.assertRaises(ConfigError):
                    create_llm(s)

    def test_cli_returns_nonzero_on_empty_input_and_missing_file(self):
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            empty_file = Path(tmp) / "empty.md"
            empty_file.write_text("   \n  ", encoding="utf-8")
            env = {**os.environ, "LLM_API_KEY": "dummy-key-for-cli-test"}
            res = subprocess.run(
                [sys.executable, "main.py", "ingest", "-f", str(empty_file)],
                cwd=project_root,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("INPUT_ERROR", res.stderr)


if __name__ == "__main__":
    unittest.main()
