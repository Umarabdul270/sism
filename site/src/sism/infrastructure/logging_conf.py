"""Structured logging configuration.

Every log record carries the ``run_id`` so that diagnostics from concurrent
scenario sweeps can be separated after the fact. Human-readable output on a
TTY, JSON lines when redirected - the JSON form is what the thesis audit
trail relies on.
"""

from __future__ import annotations

import logging
import sys

import structlog


def configure_logging(level: str = "INFO", json_output: bool | None = None) -> None:
    """Configure structlog and the stdlib logging bridge.

    Parameters
    ----------
    level
        Logging level name, e.g. ``"INFO"`` or ``"DEBUG"``.
    json_output
        Force JSON lines. ``None`` selects automatically: JSON when stderr is
        not a TTY, console-friendly rendering when it is.
    """
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=numeric)

    use_json = (not sys.stderr.isatty()) if json_output is None else json_output
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if use_json
        else structlog.dev.ConsoleRenderer(colors=True)
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound logger for ``name``.

    Parameters
    ----------
    name
        Usually ``__name__`` of the calling module.
    """
    return structlog.get_logger(name)
