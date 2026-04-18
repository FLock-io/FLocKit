"""
Unit tests for ``flockit_logger``.

These tests focus on behaviour that is easy to regress silently:

    * ``setup_logger`` honours ``FLOCKIT_LOG_*`` environment variables when the
      corresponding keyword argument is not provided.
    * Rotating file sinks are actually written to disk.
    * ``log_duration`` emits a single-line duration log with the supplied
      context and attaches a traceback on failure.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from flockit_logger import get_logger, log_duration, setup_logger


@pytest.fixture(autouse=True)
def _reset_logger_after_test():
    """Make sure no file sinks from a previous test leak into the next one."""
    yield
    # Reinstall the default stderr-only configuration so subsequent tests
    # start from a predictable baseline.
    setup_logger(level="INFO", log_file=None)


def _read_log_file(path: Path) -> str:
    """Read a loguru log file, tolerating late flushes from the enqueue thread."""
    for _ in range(50):
        if path.exists() and path.stat().st_size > 0:
            return path.read_text(encoding="utf-8")
        time.sleep(0.02)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_setup_logger_writes_to_file(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "flockit.log"
    setup_logger(level="DEBUG", log_file=str(log_path))

    logger = get_logger("test_module")
    logger.info("hello from unit test")

    # Force the queue to flush by replacing the sink (setup_logger calls
    # ``logger.remove()`` which waits for pending records to drain).
    setup_logger(level="INFO", log_file=None)

    content = _read_log_file(log_path)
    assert "hello from unit test" in content
    assert "test_module" in content


def test_env_variables_override_defaults(tmp_path: Path, monkeypatch) -> None:
    log_path = tmp_path / "env.log"
    monkeypatch.setenv("FLOCKIT_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("FLOCKIT_LOG_FILE", str(log_path))

    setup_logger()  # all args omitted -> env should win

    logger = get_logger("env_test")
    logger.debug("should-be-dropped")
    logger.warning("kept-warning")

    setup_logger(level="INFO", log_file=None)

    content = _read_log_file(log_path)
    assert "kept-warning" in content
    assert "should-be-dropped" not in content


def test_log_duration_success(tmp_path: Path) -> None:
    log_path = tmp_path / "duration.log"
    setup_logger(level="DEBUG", log_file=str(log_path))
    logger = get_logger("dur")

    with log_duration(logger, "unit_op", comm_round=2, backend="PyTorch"):
        time.sleep(0.01)

    setup_logger(level="INFO", log_file=None)
    content = _read_log_file(log_path)
    assert re.search(
        r"unit_op finished \| duration=\d+\.\d+s \| comm_round=2 backend=PyTorch",
        content,
    ), content


def test_log_duration_failure_attaches_traceback(tmp_path: Path) -> None:
    log_path = tmp_path / "duration_err.log"
    setup_logger(level="DEBUG", log_file=str(log_path))
    logger = get_logger("dur_err")

    with pytest.raises(RuntimeError):
        with log_duration(logger, "bad_op", client="w1"):
            raise RuntimeError("boom")

    setup_logger(level="INFO", log_file=None)
    content = _read_log_file(log_path)
    assert "bad_op failed" in content
    assert "client=w1" in content
    assert "RuntimeError: boom" in content
    assert "Traceback" in content


def test_threshold_downgrades_fast_events(tmp_path: Path) -> None:
    log_path = tmp_path / "thresh.log"
    setup_logger(level="WARNING", log_file=str(log_path))
    logger = get_logger("thresh")

    # Fast event below the threshold is emitted at DEBUG, which is below the
    # configured WARNING level and therefore suppressed.
    with log_duration(logger, "quick", level="INFO", threshold_seconds=10.0):
        pass

    setup_logger(level="INFO", log_file=None)
    content = _read_log_file(log_path)
    assert "quick finished" not in content
