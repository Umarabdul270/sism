"""Unit tests for the simplified formulations (sprint S4).

These tests isolate the pieces that are easy to get subtly wrong:

* the kinematic exponent must come out of the *section*, so a triangular furrow
  gives 4/3 and a wide rectangular one approaches 5/3;
* the kinematic interface flux must be the donor (left) value, because that is
  what the exact Riemann solution gives for a convex increasing ``K`` with
  ``K(0) = 0`` - the two plausible alternatives both look right and are wrong;
* the zero-inertia interface discharge must carry the sign of its friction
  slope, and must not divide by a vanishing depth;
* the volume-balance integral of the hydrograph must be exact across the cutoff
  step, since that integral is the left-hand side of the Lewis-Milne balance;
* the advance trajectory must be monotone during the advance phase.
"""

from __future__ import annotations

import numpy as np
import pytest

from sism.application.runner import run_simulation
from sism.application.setup import build_setup
from sism.domain.enums import FlowRegime
from sism.domain.geometry.border import RectangularSection
from sism.domain.geometry.furrow import PowerLawSection, TriangularSection
from sism.domain.solvers.kinematic import (
    KinematicWaveSolver,
    _conveyance_kernel,
    _godunov_upwind,
    kinematic_exponents,
)
from sism.domain.solvers.volume_balance import (
    VolumeBalanceSolver,
    normal_depth,
)
from sism.domain.solvers.zero_inertia import zero_inertia_interfaces
from sism.infrastructure.config import SimulationConfig

MIN_AREA = 1e-6


def _cfg(regime: FlowRegime, **numerics: object) -> SimulationConfig:
    payload = {
        "name": "unit",
        "regime": regime,
        "geometry": {
            "length": 100.0,
            "width": 0.75,
            "slope": 0.002,
            "section": "triangular",
            "params": {"z": 0.5},
            "manning_n": 0.04,
        },
        "infiltration": {
            "kind": "kostiakov_lewis",
            "params": {"k": 2.5e-5, "a": 0.45, "i_s": 4.0e-7},
        },
        "inflow": {"kind": "constant_q", "q_in": 0.0015},
        "boundary": {"upstream": "constant_q", "downstream": "free_outflow", "cutoff_time": 600.0},
        "numerics": {"t_end": 900.0, "output_interval": 300.0, **numerics},
    }
    return SimulationConfig.model_validate(payload)


# ==========================================================================
# Kinematic exponent
# ==========================================================================
def test_triangular_exponent_is_four_thirds() -> None:
    """A V-shaped furrow has m = 4/3 exactly (thesis Eq. 3.64)."""
    section = TriangularSection(z=0.5)
    area = np.array([section.area(0.1)])
    assert float(kinematic_exponents(section, area, MIN_AREA)[0]) == pytest.approx(
        4.0 / 3.0, rel=1e-6
    )


def test_wide_rectangular_exponent_approaches_five_thirds() -> None:
    """m -> 5/3 as the width grows: dP/dA -> 1 for a wide sheet."""
    area = np.array([0.1])

    def exponent(width: float) -> float:
        section = RectangularSection(width=width)
        return float(kinematic_exponents(section, area, MIN_AREA)[0])

    narrow, medium, wide = exponent(2.0), exponent(20.0), exponent(2000.0)
    assert narrow < medium < wide
    assert wide == pytest.approx(5.0 / 3.0, abs=2e-3)


def test_power_law_exponent_lies_in_the_admissible_band() -> None:
    """Every section family must give an exponent in [1, 2]."""
    section = PowerLawSection(rho1=0.5, rho2=1.5)
    area = np.array([section.area(0.1)])
    exponent = float(kinematic_exponents(section, area, MIN_AREA)[0])
    assert 1.0 <= exponent <= 2.0


def test_dry_cells_get_the_neutral_exponent() -> None:
    """A dry cell has no geometry, so it must not produce a wave speed."""
    section = TriangularSection(z=0.5)
    assert float(kinematic_exponents(section, np.array([MIN_AREA]), MIN_AREA)[0]) == pytest.approx(
        5.0 / 3.0
    )


# ==========================================================================
# Godunov flux
# ==========================================================================
def test_godunov_flux_is_the_left_donor() -> None:
    """For convex increasing K with K(0)=0 the interface carries K(A_L).

    Taking the faster side instead sends water backwards into drier cells; taking
    K(min(A_L, A_R)) freezes the front at K(0)=0. Both were observed as mass
    creation in the furrow fixture, so the donor rule is pinned here.
    """
    conveyance = np.array([0.5, 0.2, 0.9])
    speed = np.array([1.0, 5.0, 0.1])  # deliberately non-monotone in speed
    faces = _godunov_upwind(conveyance, speed)
    assert faces[0] == pytest.approx(0.5)
    assert faces[1] == pytest.approx(0.5)  # from cell 0, not the slower cell 1
    assert faces[2] == pytest.approx(0.2)  # from cell 1, not the slower cell 2
    assert faces[3] == pytest.approx(0.9)  # outlet: the last cell is the donor


def test_godunov_flux_is_conservative_on_a_full_domain() -> None:
    """The outlet must pass exactly the inflow for steady uniform flow."""
    area = np.full(8, 0.01)
    perimeter = np.full(8, 0.3)
    exponent = np.full(8, 4.0 / 3.0)
    k, _ = _conveyance_kernel(area, perimeter, exponent, 0.002, 0.04, MIN_AREA)
    faces = _godunov_upwind(k, np.zeros(8))
    assert np.allclose(faces[1:-1], k[0])
    assert faces[-1] == pytest.approx(k[-1])


def test_dry_neighbour_does_not_block_the_front() -> None:
    """A wet cell upstream of a dry one must still deliver its conveyance."""
    conveyance = np.array([0.4, 0.0])
    faces = _godunov_upwind(conveyance, np.zeros(2))
    assert faces[1] == pytest.approx(0.4)


# ==========================================================================
# Zero inertia
# ==========================================================================
def test_zero_inertia_reproduces_normal_depth_flow() -> None:
    """With no surface gradient the discharge is Manning's, exactly."""
    section = TriangularSection(z=0.5)
    q, slope, n = 0.0015, 0.002, 0.04
    depth = normal_depth(q, section, slope, n, MIN_AREA)
    area = np.full(10, float(np.asarray(section.area(depth)).reshape(-1)[0]))
    perimeter = np.ascontiguousarray(section.wetted_perimeter(np.full(10, depth)))
    faces = zero_inertia_interfaces(
        np.full(10, depth), area, perimeter, 0.5, slope, n, MIN_AREA, 5.0
    )
    assert np.allclose(faces[1:-1], q, rtol=1e-6)


def test_zero_inertia_surface_gradient_drives_flow() -> None:
    """A steeper water surface must carry more discharge than a flat one."""
    section = TriangularSection(z=0.5)
    depth = np.full(6, 0.1)
    area = np.full(6, float(np.asarray(section.area(0.1)).reshape(-1)[0]))
    perimeter = np.ascontiguousarray(section.wetted_perimeter(depth))
    flat = zero_inertia_interfaces(depth, area, perimeter, 0.5, 0.002, 0.04, MIN_AREA, 5.0)
    falling = depth.copy()
    falling[-1] = 0.05  # surface drops towards the outlet
    steeper = zero_inertia_interfaces(falling, area, perimeter, 0.5, 0.002, 0.04, MIN_AREA, 5.0)
    assert steeper[5] > flat[5]


def test_zero_inertia_backwater_does_not_produce_nan() -> None:
    """A surface rising faster than the bed gives a negative slope, not a nan."""
    section = TriangularSection(z=0.5)
    depth = np.full(6, 0.1)
    depth[-1] = 0.5  # strong backwater
    area = np.full(6, float(np.asarray(section.area(0.15)).reshape(-1)[0]))
    perimeter = np.ascontiguousarray(section.wetted_perimeter(depth))
    faces = zero_inertia_interfaces(depth, area, perimeter, 0.5, 0.002, 0.04, MIN_AREA, 5.0)
    assert np.all(np.isfinite(faces))


def test_zero_inertia_interface_velocity_is_capped() -> None:
    """The closure cannot imply a jet faster than the model's velocity ceiling.

    The cap is ``V_max * A_donor``: the conveyance is evaluated on the upstream
    cell (see the closure's notes), so that is the area the discharge has to
    pass through.
    """
    section = TriangularSection(z=0.5)
    depth = np.array([0.2, 0.001, 0.2, 0.2, 0.2, 0.2])
    area = np.ascontiguousarray(section.area(depth))
    perimeter = np.ascontiguousarray(section.wetted_perimeter(depth))
    faces = zero_inertia_interfaces(depth, area, perimeter, 0.5, 0.002, 0.04, MIN_AREA, 2.0)
    for k in range(1, 6):
        assert abs(float(faces[k])) <= 2.0 * float(area[k - 1]) + 1e-12


def test_zero_inertia_closure_is_conservative_at_a_wetting_front() -> None:
    """Discharge past a front must not exceed what the donor cell can supply.

    This is the property the whole solver rests on: the upwind rule means water
    can only leave a cell that holds it, so no interface invents a flow.
    """
    section = TriangularSection(z=0.5)
    depth = np.array([0.15, 0.10, 0.001, 0.001])
    area = np.ascontiguousarray(section.area(depth))
    perimeter = np.ascontiguousarray(section.wetted_perimeter(depth))
    faces = zero_inertia_interfaces(depth, area, perimeter, 0.5, 0.002, 0.04, MIN_AREA, 5.0)
    assert np.all(np.isfinite(faces))
    assert np.all(faces >= 0.0)
    # The face between cells 2 and 3 - both dry - carries nothing, and the face
    # into the first dry cell carries something only from the wetted cell behind.
    assert faces[3] == 0.0
    assert faces[2] > 0.0


def test_zero_inertia_closure_on_a_level_bed_drives_the_front() -> None:
    """On a level bed the surface slope alone must drive water into a dry cell.

    This is the case that used to stall: ``S_0 = 0`` leaves nothing but the
    depth difference, which an earlier version suppressed as a "dry front
    artefact", so the basin wet exactly one cell and stopped.
    """
    section = TriangularSection(z=0.5)
    depth = np.array([0.12, 0.12, 0.001])
    area = np.ascontiguousarray(section.area(depth))
    perimeter = np.ascontiguousarray(section.wetted_perimeter(depth))
    faces = zero_inertia_interfaces(depth, area, perimeter, 0.5, 0.0, 0.04, MIN_AREA, 5.0)
    assert faces[1] == 0.0  # flat surface: no flow between equal depths
    assert faces[2] > 0.0  # but the step into the dry cell carries water


# ==========================================================================
# Volume balance
# ==========================================================================
def test_hydrograph_integral_is_exact_across_cutoff() -> None:
    """The Lewis-Milne left-hand side must equal ``q_in * cutoff`` exactly."""
    setup = build_setup(_cfg(FlowRegime.VOLUME_BALANCE))
    solver = VolumeBalanceSolver()
    for t in (100.0, 599.0, 600.0, 750.0, 900.0):
        expected = 0.0015 * min(t, 600.0)
        assert solver.cumulative_inflow(setup, t) == pytest.approx(expected, rel=1e-9)


def test_advance_front_is_monotone_during_the_advance_phase() -> None:
    """The wetted length must grow while water is being applied."""
    setup = build_setup(_cfg(FlowRegime.VOLUME_BALANCE))
    solver = VolumeBalanceSolver()
    fronts = [solver.solve_front(setup, t).x for t in np.linspace(10.0, 600.0, 40)]
    assert np.all(np.diff(fronts) > 0.0)


def test_volume_balance_closes_its_own_equation() -> None:
    """Storage plus infiltration must equal the inflow at every time."""
    setup = build_setup(_cfg(FlowRegime.VOLUME_BALANCE))
    solver = VolumeBalanceSolver()
    for t in (150.0, 300.0, 600.0):
        point = solver.solve_front(setup, t)
        assert point.storage + point.infiltrated == pytest.approx(point.inflow, rel=1e-6)


def test_normal_depth_increases_with_discharge() -> None:
    """Manning's relation must be monotone in q (Eq. 3.84)."""
    section = TriangularSection(z=0.5)
    depths = [normal_depth(q, section, 0.002, 0.04, MIN_AREA) for q in (1e-4, 1e-3, 1e-2)]
    assert depths[0] < depths[1] < depths[2]


# ==========================================================================
# Registry
# ==========================================================================
@pytest.mark.parametrize(
    "regime",
    [
        FlowRegime.FULL_HD,
        FlowRegime.ZERO_INERTIA,
        FlowRegime.KINEMATIC_WAVE,
        FlowRegime.VOLUME_BALANCE,
    ],
)
def test_every_regime_builds_a_solver(regime: FlowRegime) -> None:
    """All four formulations of the comparison study must be selectable."""
    from sism.application.setup import build_solver

    solver = build_solver(regime)
    assert solver.regime is regime
    assert isinstance(solver.required_boundary_data(), set)


def test_kinematic_solver_declines_a_reflection() -> None:
    """A one-way wave cannot reflect, so it must not claim to."""
    assert "blocked_end" not in KinematicWaveSolver().required_boundary_data()


# ==========================================================================
# Solver protocol conformance
# ==========================================================================
def test_zero_inertia_runs_a_short_level_basin_event() -> None:
    """The basin case is the one zero-inertia is designed for; it must step.

    A gravity-free, friction-driven spreading flow over a level surface has no
    wetting-front slope to destabilise it, so it exercises the solver's iteration
    and timestep bookkeeping without the free-surface instability that a
    draining furrow exhibits (see the S4 report: the furrow case is not yet
    usable).
    """
    payload = {
        "name": "basin-zi",
        "regime": "zero_inertia",
        "geometry": {
            "length": 20.0,
            "width": 10.0,
            "slope": 0.0,
            "section": "rectangular",
            "params": {},
            "manning_n": 0.06,
        },
        "infiltration": {"kind": "kostiakov", "params": {"k": 2.5e-5, "a": 0.45}},
        "inflow": {"kind": "constant_q", "q_in": 0.02},
        "boundary": {"upstream": "constant_q", "downstream": "basin", "cutoff_time": 60.0},
        "numerics": {"t_end": 120.0, "output_interval": 60.0},
    }
    result = run_simulation(SimulationConfig.model_validate(payload))
    assert result.n_times >= 2
    assert np.all(np.isfinite(result.depths))
    # Water must have entered and stay inside: the basin is closed.
    assert result.ledger.inflow > 0.0
    assert result.ledger.runoff == 0.0


def test_zero_inertia_reports_iteration_diagnostics() -> None:
    """The Picard convergence record must be populated, not silently defaulted."""
    solver = _build(FlowRegime.ZERO_INERTIA)
    setup = build_setup(_cfg(FlowRegime.ZERO_INERTIA))
    state = solver.initialise(setup)
    control = solver.next_dt(state, setup, 0.0, None, 1.0)
    result = solver.step(state, setup, 0.0, control.dt)
    assert result.dt == pytest.approx(control.dt)
    assert solver.last_iterations >= 1
    assert isinstance(solver.last_iteration_converged, bool)


def test_zero_inertia_celerity_is_finite_on_a_dry_bed() -> None:
    """A dry domain has no celerity, and must not produce a nan timestep."""
    solver = _build(FlowRegime.ZERO_INERTIA)
    setup = build_setup(_cfg(FlowRegime.ZERO_INERTIA))
    state = solver.initialise(setup)
    celerity = solver.celerity(state.area, setup)
    assert np.all(np.isfinite(celerity))
    assert float(np.max(celerity)) == 0.0


def test_kinematic_next_dt_is_positive_and_finite() -> None:
    """The shared CFL controller must return a usable step for every solver."""
    solver = _build(FlowRegime.KINEMATIC_WAVE)
    setup = build_setup(_cfg(FlowRegime.KINEMATIC_WAVE))
    state = solver.initialise(setup)
    control = solver.next_dt(state, setup, 0.0, None, 300.0)
    assert control.dt > 0.0
    assert np.isfinite(control.dt)


def test_volume_balance_next_dt_is_bounded_by_the_event() -> None:
    """Without a wave speed the step is bounded by the next event, not infinity."""
    solver = _build(FlowRegime.VOLUME_BALANCE)
    setup = build_setup(_cfg(FlowRegime.VOLUME_BALANCE))
    state = solver.initialise(setup)
    control = solver.next_dt(state, setup, 0.0, None, 300.0)
    assert control.dt == pytest.approx(300.0)


def test_volume_balance_rejects_bad_shape_factors() -> None:
    """An out-of-range shape factor is a modelling error, not a warning."""
    with pytest.raises(ValueError, match="shape factor"):
        VolumeBalanceSolver(surface_shape_factor=0.0)
    with pytest.raises(ValueError, match="shape factor"):
        VolumeBalanceSolver(surface_shape_factor=1.5)


def test_volume_balance_rejects_bad_advance_exponent() -> None:
    """The advance exponent is bounded to (0, 1]."""
    with pytest.raises(ValueError, match="advance exponent"):
        VolumeBalanceSolver(advance_exponent=0.0)
    with pytest.raises(ValueError, match="advance exponent"):
        VolumeBalanceSolver(advance_exponent=2.0)


def test_volume_balance_advance_curve_helper() -> None:
    """``solve_advance_curve`` must agree with the solver's own trajectory."""
    from sism.domain.solvers.volume_balance import solve_advance_curve

    setup = build_setup(_cfg(FlowRegime.VOLUME_BALANCE))
    times = np.array([100.0, 200.0, 300.0])
    points = solve_advance_curve(setup, times)
    assert [p.t for p in points] == pytest.approx(list(times))
    assert points[0].x < points[1].x < points[2].x


def test_inflow_hydrograph_regime_rejects_a_missing_path() -> None:
    """A HYDROGRAPH inflow without a file is an incomplete specification."""
    import pydantic

    payload = {
        "name": "bad",
        "regime": "full_hd",
        "geometry": {
            "length": 50.0,
            "width": 0.75,
            "slope": 0.002,
            "section": "triangular",
            "params": {"z": 0.5},
            "manning_n": 0.04,
        },
        "infiltration": {"kind": "kostiakov", "params": {"k": 2.5e-5, "a": 0.45}},
        "inflow": {"kind": "hydrograph"},
        "boundary": {"upstream": "hydrograph", "downstream": "blocked", "cutoff_time": 60.0},
        "numerics": {"t_end": 120.0, "output_interval": 60.0},
    }
    with pytest.raises(pydantic.ValidationError):
        SimulationConfig.model_validate(payload)


def _build(regime: FlowRegime):
    """Return a solver instance for ``regime`` (small local helper)."""
    from sism.application.setup import build_solver

    return build_solver(regime)


def test_unreachable_regime_is_rejected() -> None:
    """``build_solver`` must not accept a value outside the documented set."""
    from sism.application.setup import build_solver

    with pytest.raises(ValueError, match="Unsupported flow regime"):
        build_solver("nonsense")  # type: ignore[arg-type]
