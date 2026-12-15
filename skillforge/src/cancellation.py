"""Stop a running job on request (the web app's Stop button).

The API runs one model job at a time. While a job runs, the worker opens a stop
signal here; the cancel endpoint sets it; and the job notices it at its next step:
an emitted progress event, the start of a model request, or the next streamed
chunk of a model response. Outside a job (CLI, benchmarks, tests) nothing is open
and every check is a no-op.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading


class JobCancelled(BaseException):
    """Raised inside a job when the user stops it.

    A BaseException, like KeyboardInterrupt, so the retry and fallback handlers
    (`except Exception`) in the pipeline cannot swallow it and keep working."""


_signal: threading.Event | None = None


@contextmanager
def stoppable():
    """Open a stop signal for the job run inside this block."""
    global _signal
    _signal = threading.Event()
    try:
        yield _signal
    finally:
        _signal = None


def active() -> bool:
    """True while a stoppable job is running."""
    return _signal is not None


def request_stop() -> bool:
    """Ask the running job to stop. False when no stoppable job is running."""
    signal = _signal
    if signal is None:
        return False
    signal.set()
    return True


def stop_requested() -> bool:
    signal = _signal
    return signal is not None and signal.is_set()


def check() -> None:
    """Raise JobCancelled if the running job was asked to stop."""
    if stop_requested():
        raise JobCancelled("Stopped by user.")
