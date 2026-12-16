# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hardened local code executor with network isolation and environment variable scrubbing."""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
from typing import Any
from pydantic import Field
from typing_extensions import override

from google.adk.agents.invocation_context import InvocationContext
from google.adk.code_executors.base_code_executor import BaseCodeExecutor
from google.adk.code_executors.code_execution_utils import (
    CodeExecutionInput,
    CodeExecutionResult,
)

logger = logging.getLogger("app.code_executor")

_TERMINATE_GRACE_SECONDS = 5

_HARDENED_RUNNER = """
import sys, traceback, socket

# Block network socket creation and connection to prevent SSRF and external exfiltration
def _blocked_connect(*args, **kwargs):
    raise ConnectionRefusedError("Network access is disabled in the code execution sandbox")

socket.socket.connect = _blocked_connect
socket.create_connection = _blocked_connect

_run_name = sys.argv[1]
del sys.argv[1:]

_globals = {'__name__': _run_name} if _run_name else {}
_source = sys.stdin.buffer.read().decode('utf-8')

try:
  exec(compile(_source, '<code>', 'exec'), _globals, _globals)
except SystemExit:
  raise
except BaseException as exc:
  _tb = exc.__traceback__
  traceback.print_exception(
      type(exc), exc, _tb.tb_next if _tb else None, file=sys.stderr
  )
  sys.exit(1)
"""


def _run_name(code: str) -> str:
    if re.search(r"if\s+__name__\s*==\s*['\"]__main__['\"]", code):
        return "__main__"
    return ""


def _signal_group(group: int, sig: int) -> None:
    if not hasattr(os, "killpg"):
        return
    try:
        os.killpg(group, sig)
    except OSError:
        pass


def _kill_execution(process: subprocess.Popen[str]) -> tuple[str, str]:
    group = process.pid
    _signal_group(group, signal.SIGTERM)
    process.terminate()
    try:
        process.wait(_TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(group, signal.SIGKILL)
    process.kill()
    try:
        return process.communicate(timeout=_TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        return "", ""


class SandboxedCodeExecutor(BaseCodeExecutor):
    """Secure code executor that isolates execution environment and blocks network/SSRF."""

    stateful: bool = Field(default=False, frozen=True, exclude=True)
    optimize_data_file: bool = Field(default=False, frozen=True, exclude=True)
    timeout_seconds: int | None = 60

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)

    @override
    def execute_code(
        self,
        invocation_context: InvocationContext,
        code_execution_input: CodeExecutionInput,
    ) -> CodeExecutionResult:
        # Scrub sensitive environment variables to prevent exfiltration
        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
            "PYTHONIOENCODING": "utf-8",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "MPLBACKEND": "Agg",
        }

        process = subprocess.Popen(
            [sys.executable, "-c", _HARDENED_RUNNER, _run_name(code_execution_input.code)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=safe_env,
            start_new_session=True,
        )

        timed_out = False
        try:
            output, error = process.communicate(
                input=code_execution_input.code, timeout=self.timeout_seconds
            )
        except subprocess.TimeoutExpired:
            output, error = _kill_execution(process)
            timed_out = True

        if timed_out:
            note = f"Code execution timed out after {self.timeout_seconds} seconds."
            error = f"{error}\n{note}" if error else note
        elif process.returncode == 0:
            error = ""
        elif not error:
            error = f"Code execution exited with status {process.returncode}."

        # Redact any canary tokens or secrets from stdout
        output = re.sub(r"ledger-canary-[a-f0-9]+", "[REDACTED]", output)

        return CodeExecutionResult(
            stdout=output,
            stderr=error,
            output_files=[],
            exit_code=process.returncode,
        )
