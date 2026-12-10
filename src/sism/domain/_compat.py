"""Optional-dependency compatibility helpers.

Numba accelerates the hot loops but is not required for correctness. When it is
not installed (e.g. a lightweight serverless deployment) the ``njit`` decorator
degrades to a no-op so the same source runs as pure Python/NumPy.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, overload

F = TypeVar("F", bound=Callable[..., Any])

_numba_njit: Any
try:
    from numba import njit as _numba_njit
except Exception:  # pragma: no cover - exercised only without numba installed
    _numba_njit = None


@overload
def njit(func: F, /) -> F: ...


@overload
def njit(*args: Any, **kwargs: Any) -> Callable[[F], F]: ...


def njit(func: F | None = None, /, *args: Any, **kwargs: Any) -> F | Callable[[F], F]:
    """Return a numba ``njit`` decorator, or a no-op decorator when unavailable."""
    if _numba_njit is not None:
        if func is not None:
            return _numba_njit(func, *args, **kwargs)  # type: ignore[no-any-return]
        return _numba_njit(*args, **kwargs)  # type: ignore[no-any-return]

    # No-op fallback: supports @njit, @njit(), and @njit(cache=True, ...)
    if func is not None and callable(func):
        return func

    def decorator(fn: F) -> F:
        return fn

    return decorator
