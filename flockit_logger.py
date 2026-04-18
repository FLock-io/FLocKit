"""
flockit_logger.py - Centralized logging configuration for the FLocKit project.

Provides a standardised logging setup used across the entire FLocKit
project. Wraps loguru to enforce consistent formatting, timestamp style,
and log levels. All modules should import their logger from here instead of
configuring loguru directly so that one console / file sink configuration
applies project-wide.

Key Functions:
    setup_logger    - One-time global logger configuration (called from main).
    get_logger      - Returns a contextualised logger bound to a module name.
    log_duration    - Context manager emitting a structured timing log line.

Log Format:
    2025-06-15 14:30:45 | INFO     | module_name:function:42 | Message here

Environment:
    FLOCKIT_LOG_LEVEL       - Console / file log level (default: ``INFO``).
    FLOCKIT_LOG_FILE        - Path to a rotating log file (default: none).
    FLOCKIT_LOG_ROTATION    - Loguru rotation policy (default: ``10 MB``).
    FLOCKIT_LOG_RETENTION   - Loguru retention policy (default: ``7 days``).

Usage:
    # In main.py (once at startup):
    from flockit_logger import setup_logger
    setup_logger(level="INFO", log_file="logs/flockit.log")

    # In every other module:
    from flockit_logger import get_logger
    logger = get_logger(__name__)
    logger.info("Model initialized successfully")
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

from loguru import logger as _raw_logger

if TYPE_CHECKING:
    from loguru import Logger

# -----------------------------------------------------------------------------
# Format constants
# -----------------------------------------------------------------------------

LOG_FORMAT: str = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[name]}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>"
)

LOG_FORMAT_FILE: str = (
    "{time:YYYY-MM-DD HH:mm:ss} | "
    "{level: <8} | "
    "{extra[name]}:{function}:{line} | "
    "{message}"
)

# Whether setup_logger() has already been called.
_initialized: bool = False


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

def setup_logger(
    level: str | None = None,
    log_file: str | None = None,
    rotation: str | None = None,
    retention: str | None = None,
) -> None:
    """
    Configure the global FLocKit logger. Call this **once** at application startup.

    Removes any pre-existing loguru sinks and installs a standardized console
    handler (and optionally a file handler) with the FLocKit log format.

    Any argument left as ``None`` is resolved from the corresponding
    ``FLOCKIT_LOG_*`` environment variable and finally from a sensible default.
    This makes it safe for callers to forward ``None`` from their own config.

    Args:
        level: Minimum log level for console output (``DEBUG``, ``INFO``,
            ``WARNING``, ``ERROR``). Defaults to ``FLOCKIT_LOG_LEVEL`` or ``INFO``.
        log_file: Optional path to a log file. If provided, a rotating file
            handler is added alongside the console handler. Defaults to
            ``FLOCKIT_LOG_FILE`` (no file sink when unset).
        rotation: Size- or time-based rotation policy. Defaults to
            ``FLOCKIT_LOG_ROTATION`` or ``10 MB``.
        retention: Retention policy for rotated files. Defaults to
            ``FLOCKIT_LOG_RETENTION`` or ``7 days``.
    """
    global _initialized  # noqa: PLW0603

    resolved_level = (level or os.getenv("FLOCKIT_LOG_LEVEL") or "INFO").upper()
    resolved_file = log_file if log_file is not None else os.getenv("FLOCKIT_LOG_FILE")
    if resolved_file is not None:
        resolved_file = resolved_file.strip() or None
    resolved_rotation = rotation or os.getenv("FLOCKIT_LOG_ROTATION") or "10 MB"
    resolved_retention = retention or os.getenv("FLOCKIT_LOG_RETENTION") or "7 days"

    _raw_logger.remove()
    _raw_logger.configure(extra={"name": "flockit"})

    # Console handler (stderr) with coloured output.
    _raw_logger.add(
        sys.stderr,
        format=LOG_FORMAT,
        level=resolved_level,
        enqueue=False,
        backtrace=False,
        diagnose=False,
    )

    # Optional rotating file handler (no ANSI colour codes).
    if resolved_file:
        # Best-effort directory creation so callers can point at a nested path.
        try:
            parent = os.path.dirname(os.path.abspath(resolved_file))
            if parent:
                os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            _raw_logger.bind(name="flockit_logger").warning(
                f"Could not create log directory for '{resolved_file}': {exc}"
            )

        _raw_logger.add(
            resolved_file,
            format=LOG_FORMAT_FILE,
            level=resolved_level,
            rotation=resolved_rotation,
            retention=resolved_retention,
            enqueue=True,
            backtrace=False,
            diagnose=False,
        )

    _initialized = True
    _raw_logger.bind(name="flockit_logger").info(
        f"Logger initialised | level={resolved_level} | "
        f"file={resolved_file or 'stderr-only'} | "
        f"rotation={resolved_rotation} | retention={resolved_retention}"
    )


def get_logger(name: str) -> "Logger":
    """
    Return a logger instance bound to the given module *name*.

    The *name* appears in every log line, making it easy to trace which
    module produced a particular message.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A loguru ``Logger`` instance with the *name* extra field set.

    Example:
        >>> from flockit_logger import get_logger
        >>> logger = get_logger(__name__)
        >>> logger.info("Training started")
        2025-06-15 14:30:45 | INFO     | my_module:train:55 | Training started
    """
    # If setup_logger() has not been called yet, install a sensible default
    # so that early import-time log calls are not silently lost.
    if not _initialized:
        setup_logger()

    return _raw_logger.bind(name=name)


@contextmanager
def log_duration(
    logger: "Logger",
    label: str,
    *,
    level: str = "INFO",
    threshold_seconds: float = 0.0,
    **context: object,
) -> Iterator[None]:
    """
    Context manager that emits a single-line duration log on exit.

    This is the canonical helper for timing federated-learning critical paths
    (``train`` / ``evaluate`` / ``aggregate``) so every call site uses the
    same structured format and the same level.

    Usage:
        with log_duration(logger, "train", comm_round=7):
            ...

    On success the emitted message looks like::

        train finished | duration=12.345s | comm_round=7

    On exception the duration is emitted at ``ERROR`` level and the exception
    is re-raised with its traceback attached.

    Args:
        logger: A loguru logger (typically from :func:`get_logger`).
        label: Short human-readable operation name (e.g. ``"train"``).
        level: Success log level.
        threshold_seconds: If positive, successful events faster than this
            threshold are downgraded to ``DEBUG`` to avoid log spam for
            cheap operations.
        **context: Extra key=value pairs appended to the emitted line for
            correlation (for example ``comm_round=5, client_id="worker-2"``).
    """
    start = time.perf_counter()
    try:
        yield
    except BaseException as exc:  # pragma: no cover - exercised via tests
        duration = time.perf_counter() - start
        ctx_str = (" | " + " ".join(f"{k}={v}" for k, v in context.items())) if context else ""
        logger.opt(exception=True).error(
            f"{label} failed | duration={duration:.3f}s{ctx_str} | error={exc}"
        )
        raise
    duration = time.perf_counter() - start
    ctx_str = (" | " + " ".join(f"{k}={v}" for k, v in context.items())) if context else ""
    effective_level = "DEBUG" if 0.0 < duration < threshold_seconds else level
    logger.log(effective_level, f"{label} finished | duration={duration:.3f}s{ctx_str}")
