"""Environment and installation smoke tests.

Marked ``verification`` because a thesis result may only be cited if these
pass in the environment that produced it: they assert that the numerical
stack actually imports and that the JIT compiler works.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.verification


def test_numerical_stack_imports() -> None:
    """The pinned scientific stack must be importable and recent."""
    import matplotlib
    import numba
    import pandas
    import scipy

    assert tuple(int(p) for p in np.__version__.split(".")[:2]) >= (2, 0)
    assert tuple(int(p) for p in scipy.__version__.split(".")[:2]) >= (1, 10)
    assert tuple(int(p) for p in pandas.__version__.split(".")[:2]) >= (2, 0)
    assert tuple(int(p) for p in matplotlib.__version__.split(".")[:2]) >= (3, 7)
    assert tuple(int(p) for p in numba.__version__.split(".")[:2]) >= (0, 60)


def test_numba_jit_compiles() -> None:
    """Numba must compile and execute a kernel in this environment.

    Guards against the classic failure where a solver silently falls back to
    pure Python and a calibration sweep becomes unusable.
    """
    from numba import njit

    @njit(cache=True, fastmath=False)
    def rusanov_alpha(depth: np.ndarray, velocity: np.ndarray) -> float:
        g = 9.81
        best = 0.0
        for i in range(depth.size):
            lam = abs(velocity[i]) + np.sqrt(g * depth[i])
            if lam > best:
                best = lam
        return best

    depth = np.array([0.1, 0.2])
    velocity = np.array([0.5, 0.0])
    alpha = rusanov_alpha(depth, velocity)

    # The Rusanov wave-speed estimate is the maximum of |V| + sqrt(g*h) over
    # the interface pair, not the value at either cell in isolation.
    expected = float(np.max(np.abs(velocity) + np.sqrt(9.81 * depth)))
    assert alpha == pytest.approx(expected, rel=1e-12)


def test_cli_is_installed() -> None:
    """The console entry point resolves to the CLI application."""
    from sism.interfaces.cli import app

    assert app.info.name == "sism"
