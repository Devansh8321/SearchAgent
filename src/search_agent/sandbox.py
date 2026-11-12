"""A disposable Docker container in which the model may download, unpack and run things.

Only the run's workspace directory is shared with the host. Command output is
shown to the model but is never evidence; a file becomes citable only when the
host reads it from the workspace (see `read_file` in agent.py).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_IMAGE = "python:3.12-bookworm"  # git, curl, unzip, gcc, make, python
COMMAND_SECONDS = 300
OUTPUT_HEAD, OUTPUT_TAIL = 2_000, 6_000


class Sandbox:
    """Use as a context manager; the container is removed on exit."""

    def __init__(self, workspace: Path, image: str = DEFAULT_IMAGE) -> None:
        self.workspace = workspace
        self.image = image
        self.container = ""

    def __enter__(self) -> Sandbox:
        self.workspace.mkdir(parents=True, exist_ok=True)
        started = subprocess.run(
            [
                "docker", "run", "--detach", "--rm",
                "--runtime", "runc",  # no GPU needed; an nvidia default runtime starts slowly
                "--user", f"{os.getuid()}:{os.getgid()}",  # workspace files stay ours
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--memory", "4g", "--cpus", "2", "--pids-limit", "512",
                "--env", "HOME=/tmp", "--workdir", "/work",
                "--volume", f"{self.workspace.resolve()}:/work",
                self.image, "sleep", "infinity",
            ],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if started.returncode:
            raise RuntimeError(f"sandbox did not start: {started.stderr.strip()[-500:]}")
        self.container = started.stdout.strip()
        return self

    def __exit__(self, *exc: object) -> None:
        subprocess.run(
            ["docker", "rm", "--force", self.container], capture_output=True, check=False
        )

    def run(self, command: str, timeout: int = COMMAND_SECONDS) -> dict[str, Any]:
        """Run one bash command in /work. Returns exit_code and the (shortened) output."""
        try:
            done = subprocess.run(
                ["docker", "exec", self.container,
                 "timeout", "--signal=KILL", str(timeout), "bash", "-c", command],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout + 30, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return {"exit_code": 137, "output": f"no reply from the sandbox after {timeout} s"}
        output = done.stdout.decode("utf-8", errors="replace")
        if len(output) > OUTPUT_HEAD + OUTPUT_TAIL:
            cut = len(output) - OUTPUT_HEAD - OUTPUT_TAIL
            output = (
                f"{output[:OUTPUT_HEAD]}\n[... {cut} characters cut ...]\n{output[-OUTPUT_TAIL:]}"
            )
        if done.returncode == 137:
            output += f"\n[killed: the command ran longer than {timeout} s]"
        return {"exit_code": done.returncode, "output": output}
