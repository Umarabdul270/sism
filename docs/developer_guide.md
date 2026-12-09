# Developer guide

## 1. Architectural rule (non-negotiable)

```
interfaces  →  application  →  domain  ←  infrastructure
```

- `sism/domain/**` is **pure physics**. It may import `numpy` and `numba` and other
  `sism.domain` modules — nothing else. No file access, no plotting, no logging config.
- `sism/application/**` orchestrates domain objects (runs, sweeps, calibration).
- `sism/infrastructure/**` adapts the outside world (config parsing, CSV/HDF5, plots,
  logging, provenance). It may import `domain`, never `application` or `interfaces`.
- `sism/interfaces/**` is thin: argument parsing, formatting, exit codes.

This rule is **enforced in CI** by the two `import-linter` contracts in
`pyproject.toml`. A pull request that violates it fails.

Why it matters here specifically: the thesis claims that four hydraulic formulations
can be compared under identical boundary conditions. That claim is only credible if
the physics layer cannot be contaminated by I/O decisions — so the boundary is a
scientific requirement, not a style preference.

## 2. Adding a new infiltration model

1. Create `src/sism/domain/infiltration/<name>.py` implementing `rate`,
   `cumulative`, and `inverse_cumulative` per the protocol in `base.py`.
2. Add a member to `InfiltrationKind` in `domain/enums.py`.
3. Register the required parameter names in `InfiltrationSpec._parameters_present`
   (`infrastructure/config.py`).
4. Add unit tests: parity between `dZ/dt` and `i(t)`; monotonicity of `Z(t)`;
   the inversion round-trip `inverse_cumulative(cumulative(t)) ≈ t`.
5. Add a row to `docs/theory/traceability.csv` citing the equation number.

Steps 4 and 5 are part of the definition of done: a model without a verified equation
mapping does not get merged.

## 3. Adding a new solver

Implement the `Solver` protocol (`domain/solvers/base.py`):

```python
def initialise(self, cfg) -> StateVector: ...
def step(self, state, geometry, infiltration, boundary, t, dt) -> StepResult: ...
def required_boundary_data(self) -> set[str]: ...
```

`required_boundary_data()` is a **capability declaration**. The configuration validator
uses it to reject combinations the solver cannot honour (for example, volume balance
cannot represent free outflow). Declare honestly — a solver that silently ignores a
cutback hydrograph is a scientific error, not a missing feature.

## 4. Numerical conventions

| Quantity | Unit | Notes |
|---|---|---|
| length, width, depth | m | |
| area | m² | dry floor `A_min = 1e-6 m²` |
| discharge | m³/s | per furrow, or distributed over width for border/basin |
| infiltration rate | m/s | Kostiakov `k` in m/s^a |
| time | s | |
| slope, roughness | m/m, s/m^(1/3) | |

- Never convert units inside `domain`; conversion belongs to `infrastructure/io_csv.py`.
- Never repair a non-physical state silently. `StateVector` raises on `A < A_min`.
- Every kernel gets two implementations: readable reference and `@njit(cache=True,
  fastmath=False)`, asserted equal in tests. `fastmath=False` protects mass
  conservation; do not relax it.

## 5. Running the gates locally

```bash
ruff check . && black --check . && mypy src/sism/domain && lint-imports
pytest -m "not slow" --cov=sism --cov-report=term-missing
pytest -m verification
```

Or install the hooks once: `pre-commit install`.

## 6. Reproducibility discipline

Before citing any model output in the thesis:

1. `conda list --explicit > environment.lock.txt`
2. `pytest -m verification` passes.
3. The run directory contains `run_manifest.json` with a `config_digest`.
4. Archive the manifest with the result table.

Two runs with the same `config_digest` in the same environment must produce
identical output. If they do not, that is a bug of the highest severity.
