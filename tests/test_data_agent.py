import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from agents import data_agent


class DataAgentTests(unittest.TestCase):
    def test_csv_analysis_runs_in_sandbox_and_returns_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_file = Path(temp_dir) / "sales.csv"
            data_file.write_text("amount\n10\n20\n", encoding="utf-8")
            completed = subprocess.CompletedProcess(
                args=["docker"], returncode=0, stdout="Total: 30", stderr=""
            )
            llm = Mock(
                invoke=Mock(return_value=SimpleNamespace(content="print('Total: 30')"))
            )
            with (
                patch.object(data_agent, "_find_latest_data_file", return_value=str(data_file)),
                patch.object(data_agent, "coder_llm", llm),
                patch.object(data_agent, "create_text_file"),
                patch.object(data_agent, "run_sandboxed", return_value=completed) as run,
            ):
                result = data_agent.run_data_analytics_agent(
                    "Calculate total", lambda _: True
                )

        self.assertIn("Total: 30", result)
        self.assertIn("/input/sales.csv", llm.invoke.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["input_file"], str(data_file))

    def test_malformed_csv_returns_read_error(self) -> None:
        with (
            patch.object(data_agent, "_find_latest_data_file", return_value="bad.csv"),
            patch.object(
                data_agent.pd,
                "read_csv",
                side_effect=pd.errors.ParserError("malformed csv"),
            ),
        ):
            result = data_agent.run_data_analytics_agent("Summarize")

        self.assertIn("Failed to read bad.csv", result)


if __name__ == "__main__":
    unittest.main()
