import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SANDBOX_IMAGE = os.getenv("LUXION_SANDBOX_IMAGE", "luxion-sandbox:latest")


def run_sandboxed(
    script_path: str,
    output_dir: str,
    timeout: int = 30,
    input_file: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Runs an approved script in a constrained Docker container."""
    script_path = os.path.realpath(script_path)
    output_dir = os.path.realpath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="luxion-script-") as temp_dir:
        script_dir = os.path.join(temp_dir, "work")
        os.makedirs(script_dir)
        sandbox_script = os.path.join(script_dir, "script.py")
        shutil.copyfile(script_path, sandbox_script)
        command = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "64",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--env",
            "MPLCONFIGDIR=/tmp/matplotlib",
            "--mount",
            f"type=bind,source={script_dir},target=/work,readonly",
            "--mount",
            f"type=bind,source={output_dir},target=/output",
        ]
        if input_file is not None:
            input_file = os.path.realpath(input_file)
            input_dir = os.path.join(temp_dir, "input")
            os.makedirs(input_dir)
            input_name = Path(input_file).name
            shutil.copyfile(input_file, os.path.join(input_dir, input_name))
            command.extend(
                [
                    "--mount",
                    f"type=bind,source={input_dir},target=/input,readonly",
                ]
            )
        command.extend(
            [SANDBOX_IMAGE, "python", "/work/script.py"]
        )
        try:
            return subprocess.run(
                command,
                cwd=output_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(f"Execution timed out after {timeout} seconds.") from error
