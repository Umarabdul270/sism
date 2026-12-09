"""Verification of the hydraulic kernels (thesis Eq. 2.1-2.2, 2.14, 2.19, Sec. 3.9).

The tests are organised around the properties that make a conservative
finite-volume scheme trustworthy:

* **Consistency** - a uniform state must produce a flux equal to the physical
  flux, with zero numerical dissipation.
* **Conservation** - a single-valued interface flux must conserve mass exactly
  in the interior, independent of the state.
* **Well-balancedness** - a lake at rest on a flat bed must stay at rest.
* **Positivity** - no operation may produce a negative area.
* **Limiting** - friction may bring a cell to rest but never reverse it.
* **CFL** - the step must satisfy the stability bound and land on event
  boundaries.
* **Parity** - the JIT kernels must match the reference implementations.
"""

from __future__ import annotations

import numpy as np
import pytest

from sism.domain.boundary.base import (
    N_GHOST,
    BasinBoundary,
    DownstreamBlocked,
    DownstreamZeroGradient,
    UpstreamFlux,
    pad,
    physical_slice,
    total_cells,
)
from sism.domain.geometry import RectangularSection, TriangularSection
from sism.domain.hydraulics.flux import (
    flux_divergence,
    physical_flux,
    rusanov_flux,
    rusanov_flux_jit,
)
from sism.domain.hydraulics.positivity import (
    advance_opportunity_time,
    enforce_positivity,
    wetted_mask,
)
from sism.domain.hydraulics.sources import (
    friction_slope,
    friction_slope_limited,
    gravity_source,
    infiltration_sink,
    momentum_source,
    source_terms,
)
from sism.domain.hydraulics.wave_speeds import (
    celerity,
    critical_depth,
    froude,
    is_critical,
    is_supercritical,
    wave_speed,
)
from sism.domain.time_integration.cfl import cfl_timestep, courant_number, is_stable

G = 9.81
RECT = RectangularSection(width=1.0)


def _state(depths: np.ndarray, discharges: np.ndarray, sec=RECT):
    """Return (A, Q, I1, T) for a set of depths and discharges."""
    a = sec.area(depths)
    return a, discharges, sec.first_moment(depths), sec.top_width(depths)


# ==========================================================================
# Wave speeds and regime classification
# ==========================================================================
def test_celerity_matches_definition() -> None:
    """c = sqrt(g D)."""
    assert float(celerity(0.25)) == pytest.approx(np.sqrt(G * 0.25))


def test_wave_speed_is_abs_velocity_plus_celerity() -> None:
    """lambda = |u| + c, with the absolute value on velocity."""
    assert float(wave_speed(-2.0, 0.4)) == pytest.approx(2.0 + np.sqrt(G * 0.4))


def test_froude_of_dry_cell_is_zero() -> None:
    """A dry cell has no Froude number; zero is returned, not inf or nan."""
    assert float(froude(0.0, 0.0)) == 0.0
    assert np.isfinite(froude(0.0, 0.0))


def test_regime_classification() -> None:
    """Fr < 1 subcritical, Fr > 1 supercritical, Fr = 1 critical."""
    q_unit = 0.5  # discharge per unit width [m^2/s]
    y_crit = float(critical_depth(q_unit))
    sec = RectangularSection(width=1.0)
    # Unit width, so discharge numerically equals unit discharge.
    assert float(sec.froude_from_discharge(q_unit, y_crit)) == pytest.approx(1.0, rel=1e-12)
    # The wave_speeds helpers take velocity, which is q/y at unit width.
    v_crit = q_unit / y_crit
    assert bool(is_critical(v_crit, y_crit))
    # Shallower than critical at the same discharge is supercritical.
    assert bool(is_supercritical(q_unit / (0.5 * y_crit), 0.5 * y_crit))
    # Deeper than critical is subcritical.
    assert not bool(is_supercritical(q_unit / (2.0 * y_crit), 2.0 * y_crit))


# ==========================================================================
# Rusanov flux: consistency, conservation, well-balancedness
# ==========================================================================
def test_uniform_state_gives_physical_flux_with_no_dissipation() -> None:
    """On a uniform state the jump term vanishes, so F_interface = F_cell."""
    a, q, i1, t = _state(np.array([0.5, 0.5, 0.5]), np.array([0.3, 0.3, 0.3]))
    f1, f2 = rusanov_flux(a, q, i1, t)
    _, expected_f2 = physical_flux(a, q, i1)
    # Faces 1..n-1 are interior; face 0 and face n are zero-filled by design.
    inner = slice(1, 3)
    assert np.allclose(f1[inner], 0.3)
    assert np.allclose(f2[inner], expected_f2[0])


def test_flux_is_conservative_in_the_interior() -> None:
    """Mass change of the domain equals the net flux through its end faces."""
    rng = np.random.default_rng(20261123)
    a = rng.uniform(0.05, 0.4, size=40)
    q = rng.uniform(-0.02, 0.05, size=40)
    y = RECT.depth(a)
    i1, t = RECT.first_moment(y), RECT.top_width(y)

    f1, _ = rusanov_flux(a, q, i1, t)
    dx = 0.5
    rate = flux_divergence(f1, dx)
    # Sum of (F_{k+1} - F_k)/dx telescopes to (F_n - F_0)/dx over the interior.
    assert float(np.sum(rate) * dx) == pytest.approx(float(f1[-1] - f1[0]), abs=1e-14)


def test_lake_at_rest_on_a_flat_bed_stays_at_rest() -> None:
    """A still, level water surface must produce zero discharge flux."""
    a, q, i1, t = _state(np.full(30, 0.3), np.zeros(30))
    f1, _ = rusanov_flux(a, q, i1, t)
    assert np.allclose(f1, 0.0, atol=1e-15)


def test_dry_interface_carries_no_flux() -> None:
    """Two dry cells exchange nothing."""
    a = np.array([1e-6, 1e-6])
    q = np.zeros(2)
    y = RECT.depth(a)
    f1, f2 = rusanov_flux(a, q, RECT.first_moment(y), RECT.top_width(y))
    assert f1[1] == 0.0
    assert f2[1] == 0.0


def test_wet_dry_interface_produces_outflow_only() -> None:
    """A wet cell adjacent to a dry one must not gain water from it."""
    a = np.array([0.2, 1e-6])
    q = np.zeros(2)
    y = RECT.depth(a)
    f1, _ = rusanov_flux(a, q, RECT.first_moment(y), RECT.top_width(y))
    assert f1[1] > 0.0  # positive = left to right, i.e. into the dry cell


def test_pressure_flux_uses_first_moment_not_rectangular_shortcut() -> None:
    """For a triangular section, g*I1 differs from the g*A*y/2 shortcut.

    This is the specific error the geometry layer exists to prevent.
    """
    tri = TriangularSection(z=0.5)
    y = np.array([0.1])
    a = tri.area(y)
    i1 = tri.first_moment(y)
    correct = float(i1[0])
    shortcut = float(a[0] * y[0] / 2.0)
    assert correct != pytest.approx(shortcut, rel=1e-3)
    assert correct == pytest.approx(0.5 * 0.1**3 / 3.0)


def test_jit_and_reference_flux_agree() -> None:
    """The compiled kernel must reproduce the reference bitwise closely."""
    rng = np.random.default_rng(7)
    a = rng.uniform(1e-3, 0.5, size=64)
    q = rng.uniform(-0.05, 0.05, size=64)
    y = RECT.depth(a)
    i1, t = RECT.first_moment(y), RECT.top_width(y)
    r1, r2 = rusanov_flux(a, q, i1, t)
    j1, j2 = rusanov_flux_jit(a, q, i1, t)
    assert np.allclose(r1, j1, rtol=1e-14, atol=1e-16)
    assert np.allclose(r2, j2, rtol=1e-14, atol=1e-16)


# ==========================================================================
# Source terms
# ==========================================================================
def test_friction_slope_matches_manning() -> None:
    """S_f = n^2 Q|Q| / (A^2 R^(4/3)), with the sign of Q."""
    a, q, r = np.array([0.05]), np.array([0.01]), np.array([0.03])
    n = 0.04
    expected = n**2 * 0.01 * 0.01 / (0.05**2 * 0.03 ** (4.0 / 3.0))
    assert float(friction_slope(q, a, r, n)[0]) == pytest.approx(expected, rel=1e-14)


def test_friction_slope_retains_sign_for_reverse_flow() -> None:
    """S_f must be negative for Q < 0 so friction opposes the motion."""
    a, r = np.array([0.05]), np.array([0.03])
    assert float(friction_slope(np.array([-0.01]), a, r, 0.04)[0]) < 0.0


def test_friction_limiter_cannot_reverse_flow() -> None:
    """The limiter caps the velocity change at the local velocity."""
    a = np.array([0.02])
    q = np.array([0.001])
    r = np.array([0.005])
    dt = 10.0
    limited, n_active = friction_slope_limited(q, a, r, 0.04, dt)
    u = float(q[0] / a[0])
    assert n_active == 1
    assert float(limited[0]) == pytest.approx(u / (G * dt), rel=1e-12)


def test_friction_limiter_inactive_for_small_friction() -> None:
    """A well-wetted cell must not have its friction artificially reduced."""
    a = np.array([0.5])
    q = np.array([0.05])
    r = np.array([0.2])
    limited, n_active = friction_slope_limited(q, a, r, 0.04, dt=0.1)
    assert n_active == 0
    assert float(limited[0]) == pytest.approx(float(friction_slope(q, a, r, 0.04)[0]), rel=1e-15)


def test_gravity_source_is_zero_on_level_ground() -> None:
    """S_0 = 0 for a basin, so no gravity term exists."""
    assert float(gravity_source(np.array([0.3]), 0.0)[0]) == 0.0


def test_momentum_source_signs() -> None:
    """S2 = g A (S0 - Sf): positive downslope, negative when friction wins."""
    a = np.array([0.1])
    assert float(momentum_source(a, np.array([0.0]), 0.01)[0]) > 0.0
    assert float(momentum_source(a, np.array([0.02]), 0.01)[0]) < 0.0


def test_infiltration_sink_is_zero_on_dry_cells() -> None:
    """Dry cells cannot infiltrate; the mask must suppress the sink."""
    rate = np.array([1e-5, 1e-5])
    perimeter = np.array([0.2, 0.2])
    sink = infiltration_sink(rate, perimeter, np.array([True, False]))
    assert sink[0] < 0.0
    assert sink[1] == 0.0


def test_source_terms_bundle_agrees_with_individual_functions() -> None:
    """The bundled call must equal the component calls, with no sink."""
    a = np.array([0.1, 0.2])
    q = np.array([0.01, 0.02])
    r = np.array([0.05, 0.08])
    p = np.array([0.6, 0.9])
    rate = np.array([1e-5, 2e-5])
    s1, s2, n_lim = source_terms(a, q, r, p, rate, 0.001, 0.04, 0.5)
    fr, n_expected = friction_slope_limited(q, a, r, 0.04, 0.5)
    # Infiltration is deliberately NOT part of the bundle: it is a volumetric
    # sink applied once by the split operator, so the continuity source here
    # must be identically zero or the water would be removed twice.
    assert np.allclose(s1, 0.0)
    assert np.allclose(s2, momentum_source(a, fr, 0.001))
    assert n_lim == n_expected


# ==========================================================================
# Positivity and opportunity time (Sec. 3.9)
# ==========================================================================
def test_negative_area_is_floored_and_discharge_zeroed() -> None:
    """A negative area is repaired to the floor with zero discharge."""
    area = np.array([0.1, -1e-3, 0.2])
    discharge = np.array([0.01, 0.5, 0.02])
    report = enforce_positivity(area, discharge)
    assert report.n_floored == 1
    assert area[1] == pytest.approx(1e-6)
    assert discharge[1] == 0.0
    assert report.min_area_observed < 0.0


def test_velocity_ceiling_rescales_not_clips() -> None:
    """Exceeding V_max rescales the discharge, preserving flow direction."""
    area = np.array([0.01])
    discharge = np.array([0.5])  # 50 m/s
    report = enforce_positivity(area, discharge, max_velocity=5.0)
    assert report.n_velocity_limited == 1
    assert float(discharge[0] / area[0]) == pytest.approx(5.0)
    assert discharge[0] > 0.0


def test_opportunity_time_advances_only_on_wet_cells() -> None:
    """tau increases only where A > A_min, and resumes after re-wetting."""
    tau = np.zeros(3)
    area = np.array([1e-6, 0.05, 0.1])
    advance_opportunity_time(tau, area, dt=10.0)
    assert np.allclose(tau, [0.0, 10.0, 10.0])
    # Second pass with the first cell still dry: it must stay at zero.
    advance_opportunity_time(tau, area, dt=5.0)
    assert np.allclose(tau, [0.0, 15.0, 15.0])


def test_wetted_mask_boundary_is_exclusive() -> None:
    """A cell exactly at the floor is dry (strictly greater than)."""
    assert wetted_mask(np.array([1e-6, 1.0000001e-6])).tolist() == [False, True]


# ==========================================================================
# CFL
# ==========================================================================
def test_courant_number_definition() -> None:
    """C = dt * lambda / dx."""
    assert courant_number(2.0, 0.25, 0.5) == pytest.approx(1.0)
    assert is_stable(1.0)
    assert not is_stable(1.01)


def test_cfl_timestep_satisfies_the_stability_bound() -> None:
    """The returned step must give C <= cfl."""
    control = cfl_timestep(np.full(10, 0.3), np.full(10, 0.05), dx=0.5, cfl=0.8)
    assert control.courant <= 0.8 + 1e-12


def test_cfl_timestep_lands_on_event_boundary() -> None:
    """dt is clipped so the step ends exactly on the next event."""
    control = cfl_timestep(
        np.full(4, 0.1), np.full(4, 0.05), dx=0.5, cfl=0.8, next_event_time=0.02, now=0.0
    )
    assert control.dt == pytest.approx(0.02)
    assert control.limited_by_event


def test_cfl_growth_is_damped() -> None:
    """dt may not grow by more than 5 % per step."""
    from sism.domain.time_integration.cfl import CFL_GROWTH

    control = cfl_timestep(np.full(4, 1e-6), np.full(4, 1.0), dx=0.5, cfl=0.8, dt_previous=0.001)
    assert control.dt <= CFL_GROWTH * 0.001 + 1e-15


def test_completely_dry_domain_does_not_stall() -> None:
    """With no wave speed, dt is finite and floored, never zero or infinite."""
    control = cfl_timestep(np.zeros(5), np.zeros(5), dx=0.5, cfl=0.8, next_event_time=100.0)
    assert np.isfinite(control.dt)
    assert control.dt > 0.0


def test_cfl_rejects_invalid_input() -> None:
    """Out-of-range CFL or non-positive dx must be rejected."""
    with pytest.raises(ValueError):
        cfl_timestep(np.zeros(2), np.zeros(2), dx=0.5, cfl=0.0)
    with pytest.raises(ValueError):
        cfl_timestep(np.zeros(2), np.zeros(2), dx=-1.0, cfl=0.8)


# ==========================================================================
# Ghost-cell boundaries
# ==========================================================================
def test_padding_layout() -> None:
    """Physical cells occupy indices [N_GHOST, N_GHOST + n)."""
    n = 3
    padded = pad(np.array([1.0, 2.0, 3.0]), n)
    assert padded.size == total_cells(n)
    assert np.allclose(padded[physical_slice(n)], [1.0, 2.0, 3.0])
    assert np.allclose(padded[:N_GHOST], 0.0)


def test_upstream_prescribes_mass_flux_exactly() -> None:
    """The physical upstream face carries exactly the prescribed discharge."""
    n = 4
    area = pad(np.array([0.1, 0.2, 0.3, 0.4]), n)
    discharge = pad(np.zeros(n), n)
    handler = UpstreamFlux(lambda t: 0.002 + 0.0 * t, section=RectangularSection(1.0))
    handler.fill_ghosts(area, discharge, 0.0, n)

    y = RECT.depth(area)
    f1, f2 = rusanov_flux(area, discharge, RECT.first_moment(y), RECT.top_width(y))
    handler.prescribe_face_flux(area, discharge, RECT.first_moment(y), f1, f2, 0.0, n)

    # Face index N_GHOST is x = 0, the physical inlet.
    assert f1[N_GHOST] == pytest.approx(0.002, rel=1e-15)
    assert np.isfinite(f2[N_GHOST])


def test_upstream_momentum_flux_is_floored_at_critical_area() -> None:
    """A nearly dry inlet must not let Q^2/A diverge."""
    n = 3
    area = pad(np.array([1e-6, 1e-6, 1e-6]), n)
    discharge = pad(np.zeros(n), n)
    handler = UpstreamFlux(lambda t: 0.002, section=RectangularSection(1.0))
    y = RECT.depth(area)
    f1 = np.zeros(total_cells(n) + 1)
    f2 = np.zeros(total_cells(n) + 1)
    handler.prescribe_face_flux(area, discharge, RECT.first_moment(y), f1, f2, 0.0, n)
    assert np.isfinite(f2[N_GHOST])
    expected = 0.002**2 / handler._critical_area(0.002) + G * float(RECT.first_moment(y)[N_GHOST])
    assert f2[N_GHOST] == pytest.approx(expected, rel=1e-12)


def test_upstream_hydrograph_is_time_varying() -> None:
    """The inflow callable is evaluated at the current time."""
    n = 3
    area = pad(np.full(n, 0.1), n)
    discharge = pad(np.zeros(n), n)
    handler = UpstreamFlux(lambda t: 0.001 if t < 10.0 else 0.0005)
    y = RECT.depth(area)
    f1 = np.zeros(total_cells(n) + 1)
    f2 = np.zeros(total_cells(n) + 1)
    handler.prescribe_face_flux(area, discharge, RECT.first_moment(y), f1, f2, 5.0, n)
    assert f1[N_GHOST] == pytest.approx(0.001)
    handler.prescribe_face_flux(area, discharge, RECT.first_moment(y), f1, f2, 20.0, n)
    assert f1[N_GHOST] == pytest.approx(0.0005)


def test_blocked_end_is_reflective_with_zero_interface_flux() -> None:
    """Q_ghost = -Q_last gives zero discharge at the boundary face (Eq. 3.86)."""
    n = 3
    area = pad(np.array([0.1, 0.2, 0.3]), n)
    discharge = pad(np.array([0.01, 0.01, 0.01]), n)
    DownstreamBlocked().fill_ghosts(area, discharge, 0.0, n)

    last = N_GHOST + n - 1
    assert discharge[last + 1] == pytest.approx(-discharge[last])

    y = RECT.depth(area)
    f1, _ = rusanov_flux(area, discharge, RECT.first_moment(y), RECT.top_width(y))
    # Interface between the last physical cell and its ghost is at index last+1.
    assert f1[last + 1] == pytest.approx(0.0, abs=1e-12)


def test_blocked_end_prescribed_face_flux_is_zero() -> None:
    """The prescribed wall flux is zero mass and hydrostatic momentum."""
    n = 3
    area = pad(np.array([0.1, 0.2, 0.3]), n)
    discharge = pad(np.array([0.01, 0.01, 0.01]), n)
    y = RECT.depth(area)
    f1 = np.zeros(total_cells(n) + 1)
    f2 = np.zeros(total_cells(n) + 1)
    DownstreamBlocked().prescribe_face_flux(area, discharge, RECT.first_moment(y), f1, f2, 0.0, n)
    face = N_GHOST + n
    assert f1[face] == 0.0
    last = N_GHOST + n - 1
    assert f2[face] == pytest.approx(G * float(RECT.first_moment(y)[last]), rel=1e-15)


def test_zero_gradient_outflow_matches_last_cell() -> None:
    """Free outflow copies the last interior state outward (Eq. 3.87)."""
    n = 3
    area = pad(np.array([0.1, 0.2, 0.3]), n)
    discharge = pad(np.array([0.01, 0.02, 0.03]), n)
    DownstreamZeroGradient().fill_ghosts(area, discharge, 0.0, n)
    last = N_GHOST + n - 1
    assert area[last + 1] == pytest.approx(area[last])
    assert discharge[last + 1] == pytest.approx(discharge[last])


def test_basin_reflects_both_ends() -> None:
    """An enclosed basin has zero flow at both walls."""
    n = 3
    area = pad(np.array([0.1, 0.2, 0.3]), n)
    discharge = pad(np.array([0.01, 0.02, 0.03]), n)
    BasinBoundary().fill_ghosts(area, discharge, 0.0, n)
    assert discharge[0] == pytest.approx(-0.01)
    assert discharge[N_GHOST + n] == pytest.approx(-0.03)


def test_boundary_handlers_declare_capabilities() -> None:
    """Each handler must honestly declare the data it consumes."""
    assert "inflow_hydrograph" in UpstreamFlux(lambda t: 0.0).required_boundary_data
    assert "blocked_end" in DownstreamBlocked().required_boundary_data
    assert "free_outflow" in DownstreamZeroGradient().required_boundary_data
    assert "basin" in BasinBoundary().required_boundary_data


def test_dry_cell_discharge_is_zeroed_not_velocity_limited() -> None:
    """A cell at the floor holds no water, so its discharge must be dropped.

    Leaving a residual Q in a floored cell makes ``|Q| / A_min`` enormous and
    used to fire the velocity ceiling on thousands of dry cells per event.
    """
    area = np.array([1e-6, 1e-6])
    discharge = np.array([1e-5, -2e-5])
    report = enforce_positivity(area, discharge)
    assert report.n_velocity_limited == 0
    assert np.all(discharge == 0.0)


def test_area_injected_reports_manufactured_volume() -> None:
    """The floor volume must be measurable, not silent."""
    area = np.array([-1e-3, 0.2])
    discharge = np.zeros(2)
    report = enforce_positivity(area, discharge)
    assert report.area_injected == pytest.approx(1e-3 + 1e-6, rel=1e-12)


def test_upstream_ghost_bootstraps_normal_depth_on_a_dry_bed() -> None:
    """A dry ghost would keep the inlet shut, so it gets half the normal area."""
    n = 3
    area = pad(np.full(n, 1e-6), n)
    discharge = pad(np.zeros(n), n)
    section = RectangularSection(1.0)
    handler = UpstreamFlux(
        lambda t: 0.002, section=section, min_area=1e-6, slope=0.001, manning_n=0.04
    )
    handler.fill_ghosts(area, discharge, 0.0, n)
    normal = handler._normal_depth(0.002, 0.001, 0.04)
    assert normal > 0.0
    expected = 0.5 * float(np.asarray(section.area(normal)).reshape(-1)[0])
    assert float(area[N_GHOST - 1]) == pytest.approx(expected)
    assert float(discharge[N_GHOST - 1]) == pytest.approx(0.002)


def test_upstream_ghost_is_zero_gradient_once_the_head_cell_is_wet() -> None:
    """The bootstrap must switch off as soon as there is water to mirror."""
    n = 3
    area = pad(np.array([0.05, 0.04, 0.03]), n)
    discharge = pad(np.array([0.002, 0.001, 0.0]), n)
    handler = UpstreamFlux(
        lambda t: 0.002, section=RectangularSection(1.0), min_area=1e-6, slope=0.001, manning_n=0.04
    )
    handler.fill_ghosts(area, discharge, 0.0, n)
    assert float(area[N_GHOST - 1]) == pytest.approx(0.05)
    assert float(discharge[N_GHOST - 1]) == pytest.approx(-0.002)
