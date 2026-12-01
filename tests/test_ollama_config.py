import os
import unittest
from unittest.mock import patch

from core.ollama_config import get_ollama_num_gpu


class OllamaConfigTests(unittest.TestCase):
    def test_defaults_to_cpu_when_setting_is_missing(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_ollama_num_gpu(), 0)

    def test_auto_leaves_gpu_selection_to_ollama(self) -> None:
        with patch.dict(os.environ, {"OLLAMA_NUM_GPU": "auto"}, clear=True):
            self.assertIsNone(get_ollama_num_gpu())

    def test_accepts_non_negative_layer_count(self) -> None:
        with patch.dict(os.environ, {"OLLAMA_NUM_GPU": "12"}, clear=True):
            self.assertEqual(get_ollama_num_gpu(), 12)

    def test_rejects_invalid_values(self) -> None:
        for value in ("invalid", "-1"):
            with self.subTest(value=value), patch.dict(
                os.environ, {"OLLAMA_NUM_GPU": value}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "OLLAMA_NUM_GPU"):
                    get_ollama_num_gpu()


if __name__ == "__main__":
    unittest.main()
