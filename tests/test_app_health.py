import os
import unittest
from unittest.mock import Mock, patch

import requests

from app import _startup_health


class StartupHealthTests(unittest.TestCase):
    def test_checks_ollama_models_and_n8n_health(self) -> None:
        ollama_response = Mock()
        ollama_response.json.return_value = {
            "models": [
                {"name": "llama3.1:8b"},
                {"name": "qwen2.5-coder:7b"},
                {"name": "nomic-embed-text:latest"},
            ]
        }
        n8n_response = Mock()
        with (
            patch.dict(
                os.environ,
                {
                    "OLLAMA_HOST": "http://ollama:11434",
                    "N8N_WEBHOOK_URL": "http://n8n:5678/webhook/luxion",
                },
            ),
            patch(
                "app.requests.get",
                side_effect=[ollama_response, n8n_response],
            ) as get,
        ):
            messages, embedding_ready = _startup_health()

        self.assertTrue(embedding_ready)
        self.assertTrue(any("Ollama is running" in item for item in messages))
        self.assertTrue(any("n8n health endpoint" in item for item in messages))
        self.assertEqual(get.call_args_list[0].args[0], "http://ollama:11434/api/tags")
        self.assertEqual(get.call_args_list[1].args[0], "http://n8n:5678/healthz")

    def test_n8n_is_checked_even_when_ollama_is_unavailable(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "OLLAMA_HOST": "http://ollama:11434",
                    "N8N_WEBHOOK_URL": "http://n8n:5678/webhook/luxion",
                },
            ),
            patch(
                "app.requests.get",
                side_effect=[requests.ConnectionError("offline"), Mock()],
            ) as get,
        ):
            messages, embedding_ready = _startup_health()

        self.assertFalse(embedding_ready)
        self.assertTrue(any("Ollama is unavailable" in item for item in messages))
        self.assertEqual(get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
