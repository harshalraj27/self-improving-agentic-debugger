"""Who gets blamed when validation fails (G1) and where the reason goes (G2).

- If the hidden checker itself cannot start or read its input, the result is
  VALIDATION_UNAVAILABLE (not the candidate's fault), with a host-only detail.
- If the candidate crashes or exits while being loaded or called, the result is
  BEHAVIOUR_MISMATCH, as before.
- The detail is recorded for the developer but never reaches the agent's prompt.
"""

from __future__ import annotations

import json
import subprocess
import sys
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
from tests.conftest import local_executor

REPO = Path(__file__).resolve().parent.parent
MANIFEST = load_manifest("v2", REPO / "data" / "validation")["benchmarks"]
CORRECT = REPO / "tests" / "fixtures" / "v2" / "correct"


def _fixed(code, stdout="", stderr=""):
    return lambda host, command, timeout: (code, stdout, stderr, 1.0)


# --- G1: checker failures are not blamed on the candidate --------------------

def test_missing_interpreter_is_unavailable_not_a_wrong_fix():
    result = HiddenValidator(MANIFEST["type_1.py"], executor=_fixed(127, "", "sh: python3: not found"))(
        str(CORRECT / "type_1.py"))
    assert (result.passed, result.category) == (False, VALIDATION_UNAVAILABLE)
    assert "exit code 127" in result.detail and "python3: not found" in result.detail


def test_checker_crash_before_loading_candidate_is_unavailable():
    """Replays the Windows failure: the checker's input was corrupted (an
    unescaped backslash path inside the JSON), so it crashed before loading
    the candidate. Before G1 this was reported as BEHAVIOUR_MISMATCH."""

    def corrupting_executor(host_file_path, command, timeout):
        # Hand the corrupted input straight to the real checker process.
        bad = command[4].replace("/app/", "C:\\Users\\Harshal Raj\\Temp\\")
        proc = subprocess.run([sys.executable, "-I", "-c", command[3], bad], capture_output=True, text=True,
                              timeout=timeout, cwd=str(Path(host_file_path).parent))
        return proc.returncode, proc.stdout, proc.stderr, 1.0

    result = HiddenValidator(MANIFEST["bound_1.py"], executor=corrupting_executor)(str(CORRECT / "bound_1.py"))
    assert (result.passed, result.category) == (False, VALIDATION_UNAVAILABLE)
    assert "did not start" in result.detail and "JSONDecodeError" in result.detail


@pytest.mark.parametrize("body", [
    "import os\nos._exit(3)\n",          # dies while being loaded, no report
    "import sys\nsys.exit(0)\n",         # exits while being loaded
    "raise RuntimeError('boom')\n",      # crashes while being loaded
])
def test_candidate_dying_during_load_is_still_its_fault(tmp_path, body):
    candidate = tmp_path / "candidate_src.py"
    candidate.write_text(body + "def calculate_yield(x):\n    return 0.0\n", encoding="utf-8")
    result = HiddenValidator(MANIFEST["type_1.py"], executor=local_executor)(str(candidate))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)
    assert result.detail is None


def test_python_stdout_missing_interpreter_is_unavailable():
    result = HiddenValidator(MANIFEST["py_syntax.py"], executor=_fixed(127, "", "sh: 1: python3: not found"))(
        str(CORRECT / "py_syntax.py"))
    assert (result.passed, result.category) == (False, VALIDATION_UNAVAILABLE)


def test_python_stdout_candidate_exit_127_is_its_fault(tmp_path):
    candidate = tmp_path / "c.py"
    candidate.write_text("import sys\nsys.exit(127)\n", encoding="utf-8")
    result = HiddenValidator(MANIFEST["py_syntax.py"], executor=local_executor)(str(candidate))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


# --- G2: the reason is kept, but only on the host ----------------------------

def test_executor_exception_keeps_its_reason():
    def raising(host, command, timeout):
        raise FileNotFoundError("[WinError 2] The system cannot find the file specified")

    result = HiddenValidator(MANIFEST["bound_3.cpp"], executor=raising)(str(CORRECT / "bound_3.cpp"))
    assert result.category == VALIDATION_UNAVAILABLE
    assert "FileNotFoundError" in result.detail and "WinError 2" in result.detail


def test_sanitizer_build_failure_keeps_its_reason():
    result = HiddenValidator(MANIFEST["bound_3.cpp"], executor=_fixed(97, "", "cannot find -lasan"))(
        str(CORRECT / "bound_3.cpp"))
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
    # Exit 98: sanitizer build failed AND a plain syntax check failed.
    result = HiddenValidator(MANIFEST["cpp_syntax.cpp"], executor=_fixed(98, "", "error: expected '}'"))(
        str(CORRECT / "cpp_syntax.cpp"))
    assert (result.passed, result.category, result.detail) == (False, BEHAVIOUR_MISMATCH, None)


@pytest.mark.sandbox
def test_real_compile_error_is_not_reported_as_missing_sanitizers(tmp_path):
    broken = tmp_path / "broken.cpp"
    broken.write_text("int main() {\n    return 0;\n", encoding="utf-8")
    result = HiddenValidator(MANIFEST["cpp_syntax.cpp"], executor=local_executor)(str(broken))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)
