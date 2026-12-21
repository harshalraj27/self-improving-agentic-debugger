"""Who gets blamed when validation fails (G1) and where the reason goes (G2).

- If the hidden checker itself cannot start or read its input, the result is
  VALIDATION_UNAVAILABLE (not the candidate's fault), with a host-only detail.
- If the candidate crashes or exits while being loaded or called, the result is
  BEHAVIOUR_MISMATCH, as before.
- The detail is recorded for the developer but never reaches the agent's prompt.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.agent as agent_module
from agent.agent import Agent
from agent.llm_agent import LLMResponse
from agent.validation import (
    BEHAVIOUR_MISMATCH,
    VALIDATION_UNAVAILABLE,
    HiddenValidator,
    ValidationResult,
    load_manifest,
)
from core.runners.base import ExecutionResult
from core.sandbox.sandbox_run import SandboxRun
from tests.conftest import local_run

REPO = Path(__file__).resolve().parent.parent
MANIFEST = load_manifest("v2", REPO / "tests" / "fixtures" / "v2" / "validation")["benchmarks"]
CORRECT = REPO / "tests" / "fixtures" / "v2" / "correct"


def _simulated(code, *, stdout_markers=(), stderr_markers=(), stdout="", stderr=""):
    """Executor returning a fixed run. Markers are written with the nonce the
    validator put in the harness command (argument 4: /bin/sh -c SCRIPT sh NONCE ...)."""
    def executor(host, command, timeout):
        nonce = command[4]
        out = "".join(f"{nonce} {m}\n" for m in stdout_markers) + stdout
        err = "".join(f"{nonce} {m}\n" for m in stderr_markers) + stderr
        return SandboxRun(code, out, err, 1.0)
    return executor


# --- G1: checker failures are not blamed on the candidate --------------------

def test_missing_interpreter_is_unavailable_not_a_wrong_fix():
    # The harness started, but the Python checker never announced READY.
    executor = _simulated(127, stdout_markers=["HARNESS_START"], stderr="sh: python3: not found")
    result = HiddenValidator(MANIFEST["type_1.py"], executor=executor)(str(CORRECT / "type_1.py"))
    assert (result.passed, result.category) == (False, VALIDATION_UNAVAILABLE)
    assert "exit code 127" in result.detail and "python3: not found" in result.detail


@pytest.mark.posix
def test_checker_crash_before_loading_candidate_is_unavailable():
    """Replays the Windows failure: the checker's input was corrupted (an
    unescaped backslash path inside the JSON), so it crashed before loading
    the candidate. Before G1 this was reported as BEHAVIOUR_MISMATCH."""

    def corrupting_executor(host_file_path, command, timeout):
        # Run the real harness, with the JSON input corrupted the same way.
        bad = list(command)
        bad[-1] = bad[-1].replace('"function"', '"C:\\Users\\x"')
        return local_run(host_file_path, bad, timeout)

    result = HiddenValidator(MANIFEST["bound_1.py"], executor=corrupting_executor)(str(CORRECT / "bound_1.py"))
    assert (result.passed, result.category) == (False, VALIDATION_UNAVAILABLE)
    assert "did not start" in result.detail and "JSONDecodeError" in result.detail


@pytest.mark.parametrize("body", [
    "import os\nos._exit(3)\n",          # dies while being loaded, no report
    "import sys\nsys.exit(0)\n",         # exits while being loaded
    "raise RuntimeError('boom')\n",      # crashes while being loaded
])
@pytest.mark.posix
def test_candidate_dying_during_load_is_still_its_fault(tmp_path, body):
    candidate = tmp_path / "candidate_src.py"
    candidate.write_text(body + "def calculate_yield(x):\n    return 0.0\n", encoding="utf-8")
    result = HiddenValidator(MANIFEST["type_1.py"], executor=local_run)(str(candidate))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)
    assert result.detail is None


def test_python_stdout_missing_interpreter_is_unavailable():
    executor = _simulated(127, stderr_markers=["HARNESS_START"], stderr="sh: 1: python3: not found")
    result = HiddenValidator(MANIFEST["py_syntax.py"], executor=executor)(str(CORRECT / "py_syntax.py"))
    assert (result.passed, result.category) == (False, VALIDATION_UNAVAILABLE)


@pytest.mark.posix
def test_python_stdout_candidate_exit_127_is_its_fault(tmp_path):
    candidate = tmp_path / "c.py"
    candidate.write_text("import sys\nsys.stderr.write('sh: python3: not found\\n')\nsys.exit(127)\n",
                         encoding="utf-8")
    result = HiddenValidator(MANIFEST["py_syntax.py"], executor=local_run)(str(candidate))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


# --- G2: the reason is kept, but only on the host ----------------------------

def test_executor_exception_keeps_its_reason():
    def raising(host, command, timeout):
        raise FileNotFoundError("[WinError 2] The system cannot find the file specified")

    result = HiddenValidator(MANIFEST["bound_3.cpp"], executor=raising)(str(CORRECT / "bound_3.cpp"))
    assert result.category == VALIDATION_UNAVAILABLE
    assert "FileNotFoundError" in result.detail and "WinError 2" in result.detail


def test_sanitizer_build_failure_keeps_its_reason():
    executor = _simulated(0, stderr="/usr/bin/ld: cannot find -lasan\n",
                          stderr_markers=["HARNESS_START", "SANITIZER_BUILD_UNSUPPORTED"])
    result = HiddenValidator(MANIFEST["bound_3.cpp"], executor=executor)(str(CORRECT / "bound_3.cpp"))
    assert result.category == VALIDATION_UNAVAILABLE and "-lasan" in result.detail


class _Runner:
    def __init__(self, path):
        self.path = path

    def execute(self):
        return ExecutionResult(success=True, stage="Execution", stdout="", stderr="", runtime_ms=1.0, exit_code=0)


@pytest.mark.parametrize("category", [BEHAVIOUR_MISMATCH, VALIDATION_UNAVAILABLE])
def test_detail_goes_to_the_trace_but_never_to_the_prompt(monkeypatch, tmp_path, fake_embedder, category):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent_module.RunnerFactory, "get_runner", staticmethod(lambda p: _Runner(p)))
    prompts = []

    def fake_llm(system_prompt, user_prompt, model_name="qwen2.5-coder:7b"):
        prompts.append(user_prompt)
        return LLMResponse("```python\nprint('again')\n```", 10, 5)

    monkeypatch.setattr(agent_module, "query_debugger_with_usage", fake_llm)
    target = tmp_path / "t.py"
    target.write_text("print('x')\n", encoding="utf-8")
    secret = "HOST-ONLY-DETAIL-9c1e"

    Agent(str(target), max_retries=2, job_id="d1", memory_path=str(tmp_path / "mem"),
          validator=lambda path: ValidationResult(False, category, secret)).run()

    assert all(secret not in p for p in prompts)
    trace = Path("data/telemetry/trace_d1.json").read_text(encoding="utf-8")
    metrics = json.loads(trace)["overall_metrics"]
    assert metrics["validation_detail"] == secret
    assert secret not in json.dumps(json.loads(trace)["trajectory"])


def test_candidate_that_does_not_compile_is_its_fault():
    # Sanitizer build failed AND the plain full build failed.
    executor = _simulated(0, stderr="error: expected '}'\n",
                          stderr_markers=["HARNESS_START", "CANDIDATE_BUILD_START", "CANDIDATE_BUILD_FAILED"])
    result = HiddenValidator(MANIFEST["cpp_syntax.cpp"], executor=executor)(str(CORRECT / "cpp_syntax.cpp"))
    assert (result.passed, result.category, result.detail) == (False, BEHAVIOUR_MISMATCH, None)


@pytest.mark.sandbox
def test_real_compile_error_is_not_reported_as_missing_sanitizers(tmp_path):
    broken = tmp_path / "broken.cpp"
    broken.write_text("int main() {\n    return 0;\n", encoding="utf-8")
    result = HiddenValidator(MANIFEST["cpp_syntax.cpp"], executor=local_run)(str(broken))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)
