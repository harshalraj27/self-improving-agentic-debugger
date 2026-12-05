"""DockerSandboxWrapper with a fake Docker client (no Docker needed).

run() reports timeouts and Docker errors out of band (SandboxRun).
run_in_container() keeps its existing behaviour for the runners: timeouts,
connection drops and Docker API errors all become exit code 124.
"""

from __future__ import annotations

import pytest
from docker.errors import APIError
from requests.exceptions import ConnectionError, ReadTimeout

from core.sandbox.docker_engine import DockerSandboxWrapper
from core.sandbox.sandbox_run import SandboxRun


class _FakeContainer:
    def __init__(self, wait_outcome, stdout=b"", stderr=b""):
        self.wait_outcome = wait_outcome
        self._stdout, self._stderr = stdout, stderr
        self.killed = False
        self.removed = False

    def wait(self, timeout):
        if isinstance(self.wait_outcome, Exception):
            raise self.wait_outcome
        return self.wait_outcome

    def logs(self, stdout, stderr):
        return self._stdout if stdout else self._stderr

    def kill(self):
        self.killed = True

    def remove(self, force):
        self.removed = True


class _FakeContainers:
    def __init__(self, container=None, run_error=None):
        self.container, self.run_error = container, run_error
        self.kwargs = None

    def run(self, image, **kwargs):
        self.kwargs = kwargs
        if self.run_error:
            raise self.run_error
        return self.container


def _wrapper(container=None, run_error=None):
    wrapper = DockerSandboxWrapper.__new__(DockerSandboxWrapper)   # skip docker.from_env()
    wrapper.client = type("Client", (), {})()
    wrapper.client.containers = _FakeContainers(container, run_error)
    return wrapper


def test_normal_run_returns_the_process_exit_code(tmp_path):
    container = _FakeContainer({"StatusCode": 97}, b"out", b"err")
    wrapper = _wrapper(container)
    result = wrapper.run(str(tmp_path / "c.py"), ["python3", "c.py"], timeout=5)
    assert result == SandboxRun(97, "out", "err", result.runtime_ms, timed_out=False, error=None)
    assert container.removed and not container.killed


def test_sandbox_settings_are_unchanged(tmp_path):
    wrapper = _wrapper(_FakeContainer({"StatusCode": 0}))
    wrapper.run(str(tmp_path / "c.py"), ["true"], timeout=5)
    kwargs = wrapper.client.containers.kwargs
    assert kwargs["network_disabled"] is True and kwargs["mem_limit"] == "128m"
    assert list(kwargs["volumes"].values()) == [{"bind": "/app", "mode": "ro"}]


def test_read_timeout_is_reported_as_timed_out(tmp_path):
    container = _FakeContainer(ReadTimeout("wait timed out"), b"partial", b"")
    result = _wrapper(container).run(str(tmp_path / "c.py"), ["x"], timeout=5)
    assert (result.timed_out, result.error, result.exit_code, result.stdout) == (True, None, -1, "partial")
    assert container.killed and container.removed


def test_connection_error_is_treated_as_timeout_existing_behaviour(tmp_path):
    """Documented behaviour kept for this PR: on Windows the Docker named pipe
    can drop during long runs, surfacing as ConnectionError; it is handled
    like a timeout."""
    container = _FakeContainer(ConnectionError("pipe dropped"))
    result = _wrapper(container).run(str(tmp_path / "c.py"), ["x"], timeout=5)
    assert (result.timed_out, result.error) == (True, None)
    assert container.killed and container.removed


def test_api_error_is_an_infrastructure_error_not_a_timeout(tmp_path):
    result = _wrapper(run_error=APIError("image not found")).run(str(tmp_path / "c.py"), ["x"], timeout=5)
    assert result.timed_out is False
    assert result.error.startswith("APIError:") and "image not found" in result.error


# --- legacy interface used by the runners: unchanged -----------------------

def test_legacy_success_passes_through(tmp_path):
    out = _wrapper(_FakeContainer({"StatusCode": 3}, b"o", b"e")).run_in_container(str(tmp_path / "c.py"), ["x"], 5)
    assert out[:3] == (3, "o", "e")


@pytest.mark.parametrize("outcome", [ReadTimeout("t"), ConnectionError("c")])
def test_legacy_timeout_and_connection_error_map_to_124(tmp_path, outcome):
    out = _wrapper(_FakeContainer(outcome)).run_in_container(str(tmp_path / "c.py"), ["x"], 5)
    assert out[:3] == (124, "", "Execution exceeded timeout of 5s")


def test_legacy_api_error_maps_to_124(tmp_path):
    out = _wrapper(run_error=APIError("boom")).run_in_container(str(tmp_path / "c.py"), ["x"], 7)
    assert out[:3] == (124, "", "Execution exceeded timeout of 7s")


def test_legacy_keeps_captured_stderr_on_timeout(tmp_path):
    out = _wrapper(_FakeContainer(ReadTimeout("t"), b"", b"partial err")).run_in_container(
        str(tmp_path / "c.py"), ["x"], 5)
    assert out[:3] == (124, "", "partial err")
