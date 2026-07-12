"""Request-scoped step timing for Cloud Logging.

Collects named step durations on a ContextVar so middleware can emit one
structured log line per request. Safe to call outside a request (CLI/tests):
``step`` / ``timed`` become no-ops when no collector is active.
"""

from __future__ import annotations

import asyncio
import functools
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
_steps_var: ContextVar[dict[str, float] | None] = ContextVar("steps", default=None)


def start_request(request_id: str) -> None:
    """Begin a request scope with a fresh step collector."""
    request_id_var.set(request_id)
    _steps_var.set({})


def collected_steps() -> dict[str, float]:
    """Return a copy of step durations recorded for the current request."""
    steps = _steps_var.get()
    return dict(steps) if steps is not None else {}


@contextmanager
def step(name: str) -> Iterator[None]:
    """Time a block and accumulate seconds under ``name``.

    Nested or repeated uses of the same name add to the existing total.
    Does nothing when no request has called ``start_request``.
    """
    steps = _steps_var.get()
    if steps is None:
        yield
        return

    t0 = time.perf_counter()
    try:
        yield
    finally:
        steps[name] = steps.get(name, 0.0) + (time.perf_counter() - t0)


def timed(name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that wraps a sync or async function in ``step(name)``."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        if asyncio.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                with step(name):
                    return await fn(*args, **kwargs)  # type: ignore[misc]

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with step(name):
                return fn(*args, **kwargs)

        return sync_wrapper

    return decorator
