import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.coding_agent import _run_python_file
from agents.script_sandbox import run_sandboxed


class CodingAgentSandboxTests(unittest.TestCase):
    def test_approved_script_returns_sandbox_output(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["docker"], returncode=0, stdout="42\n", stderr=""
        )
        with patch("agents.coding_agent.run_sandboxed", return_value=completed):
            success, output = _run_python_file("script.py")

        self.assertTrue(success)
        self.assertIn("42", output)

    def test_infinite_script_timeout_is_reported(self) -> None:
        with patch(
            "agents.coding_agent.run_sandboxed",
            side_effect=TimeoutError("Execution timed out after 30 seconds."),
        ):
            success, output = _run_python_file("infinite_loop.py")

        self.assertFalse(success)
        self.assertIn("timed out", output)

    def test_docker_timeout_is_converted_to_clear_timeout_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            script = Path(temp_dir) / "script.py"
            script.write_text("while True: pass", encoding="utf-8")
            with patch(
                "agents.script_sandbox.subprocess.run",
                side_effect=subprocess.TimeoutExpired("docker", 5),
            ):
                with self.assertRaisesRegex(TimeoutError, "5 seconds"):
                    run_sandboxed(str(script), str(Path(temp_dir) / "output"), timeout=5)

    def test_container_disables_network_and_times_out(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            script = Path(temp_dir) / "script.py"
            script.write_text("print('offline')", encoding="utf-8")
            output_dir = Path(temp_dir) / "output"
            completed = subprocess.CompletedProcess(
                args=["docker"], returncode=0, stdout="offline", stderr=""
            )
            with patch(
                "agents.script_sandbox.subprocess.run", return_value=completed
            ) as run:
                run_sandboxed(str(script), str(output_dir), timeout=7)

        command = run.call_args.args[0]
        self.assertIn("--network", command)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertEqual(run.call_args.kwargs["timeout"], 7)
        self.assertIn("--read-only", command)

    def test_sandbox_input_uses_original_filename(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            script = Path(temp_dir) / "script.py"
            script.write_text("print('ok')", encoding="utf-8")
            input_file = Path(temp_dir) / "sales.csv"
            input_file.write_text("month,revenue\nMay,21000\n", encoding="utf-8")
            observed_input_files = []
            completed = subprocess.CompletedProcess(
                args=["docker"], returncode=0, stdout="ok", stderr=""
            )

            def fake_run(command, **kwargs):
                input_mount = next(
                    part for part in command if ",target=/input,readonly" in part
                )
                input_dir = input_mount.split("source=", 1)[1].split(",target=", 1)[0]
                observed_input_files.extend(
                    path.name for path in Path(input_dir).iterdir()
                )
                return completed

            with patch(
                "agents.script_sandbox.subprocess.run", side_effect=fake_run
            ):
                run_sandboxed(
                    str(script),
                    str(Path(temp_dir) / "output"),
                    input_file=str(input_file),
                )

        self.assertEqual(observed_input_files, ["sales.csv"])


if __name__ == "__main__":
    unittest.main()
