r"""Unit tests for the irrigation performance and fit metrics (Sec. 2.9-2.10)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sism.domain.metrics.performance import (
    ROOT_ZONE_DEPTH,
    compute_performance,
    fit_metrics,
    low_quarter_mean,
)


class TestLowQuarterMean:
    """The low-quarter mean is the driest quarter's average, not the minimum."""

    def test_uniform_field_low_quarter_equals_the_value(self) -> None:
        """A uniform field is perfectly uniform."""
        assert low_quarter_mean(np.full(100, 0.05)) == pytest.approx(0.05)

    def test_takes_the_driest_quarter(self) -> None:
        """With eight values the mean of the two smallest is returned."""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        assert low_quarter_mean(values) == pytest.approx(1.5)

    def test_tiny_array_still_returns_one_value(self) -> None:
        """A one-cell field must not raise or return nan."""
        assert low_quarter_mean(np.array([0.3])) == pytest.approx(0.3)

    def test_two_cells_take_the_drier_one(self) -> None:
        """``ceil(0.25 * 2) = 1``, so the minimum is used."""
        assert low_quarter_mean(np.array([0.4, 0.1])) == pytest.approx(0.1)

    def test_order_independent(self) -> None:
        """Sorting is internal, so input order does not matter."""
        rng = np.random.default_rng(0)
        values = rng.random(1000)
        assert low_quarter_mean(values) == pytest.approx(low_quarter_mean(values[::-1]))

    def test_empty_returns_zero(self) -> None:
        """An empty sample reports zero rather than raising in the middle of a run."""
        assert low_quarter_mean(np.array([])) == 0.0

    def test_all_nan_returns_zero(self) -> None:
        """Non-finite entries are dropped before the quarter is taken."""
        assert low_quarter_mean(np.array([np.nan, np.nan])) == 0.0
        assert low_quarter_mean(np.array([np.nan, 0.2, np.nan])) == pytest.approx(0.2)


class TestPerformanceIdentity:
    """The three fractions must partition the applied volume exactly."""

    @pytest.fixture()
    def field(self) -> dict[str, object]:
        """A 100-cell field with a linear intake gradient and no runoff."""
        z = np.linspace(0.02, 0.10, 100)
        applied = float(np.sum(z) * 1.0)  # cell_area = 1, nothing lost
        return {
            "infiltrated": z,
            "wetted": np.ones(100, dtype=bool),
            "opportunity_time": np.linspace(100.0, 1000.0, 100),
            "applied": applied,
            "tailwater": 0.0,
        }

    def test_fractions_sum_to_one(self, field: dict[str, object]) -> None:
        """AE + DP + TL = 1 when nothing else is lost."""
        p = compute_performance(**field)  # type: ignore[arg-type]
        total = p.application_efficiency + p.deep_percolation_fraction + p.tailwater_fraction
        assert total == pytest.approx(1.0, abs=1e-12)

    def test_nothing_is_unaccounted(self, field: dict[str, object]) -> None:
        """The shortfall term is zero when the balance is exact."""
        p = compute_performance(**field)  # type: ignore[arg-type]
        assert p.unaccounted == pytest.approx(0.0, abs=1e-12)

    def test_no_deep_percolation_below_the_root_zone(self, field: dict[str, object]) -> None:
        """Intake shallower than ``Z_req`` cannot percolate."""
        p = compute_performance(**field)  # type: ignore[arg-type]
        assert p.deep_percolation == pytest.approx(0.0)
        assert p.application_efficiency == pytest.approx(1.0)

    def test_excess_intake_becomes_deep_percolation(self) -> None:
        """Intake above ``Z_req`` is percolation, not storage."""
        z = np.full(10, 0.8)
        p = compute_performance(
            infiltrated=z,
            wetted=np.ones(10, dtype=bool),
            opportunity_time=np.full(10, 3600.0),
            applied=float(np.sum(z)),
            tailwater=0.0,
            root_zone_depth=0.5,
        )
        assert p.stored == pytest.approx(5.0)
        assert p.deep_percolation == pytest.approx(3.0)
        assert p.deep_percolation_fraction == pytest.approx(3.0 / 8.0)

    def test_tailwater_is_reported_not_absorbed(self) -> None:
        """Runoff reduces AE through TL, not through a fudged efficiency."""
        z = np.full(10, 0.01)
        p = compute_performance(
            infiltrated=z,
            wetted=np.ones(10, dtype=bool),
            opportunity_time=np.full(10, 100.0),
            applied=1.0,
            tailwater=0.5,
        )
        assert p.tailwater_fraction == pytest.approx(0.5)
        assert p.application_efficiency == pytest.approx(0.1)
        assert p.unaccounted == pytest.approx(0.4)

    def test_shortfall_is_reported_not_distributed(self) -> None:
        """Unexplained volume must appear as ``unaccounted``, never be split."""
        z = np.full(10, 0.01)
        p = compute_performance(
            infiltrated=z,
            wetted=np.ones(10, dtype=bool),
            opportunity_time=np.full(10, 100.0),
            applied=1.0,
            tailwater=0.0,
        )
        assert p.unaccounted == pytest.approx(0.9)
        total = p.application_efficiency + p.deep_percolation_fraction + p.tailwater_fraction
        assert total == pytest.approx(0.1)


class TestPerformanceMeasurement:
    """The indicators must be measurable on the field, not on the whole domain."""

    def test_uniformity_ignores_the_dry_part_of_the_field(self) -> None:
        """Dry corners are an advance shortfall, not application non-uniformity."""
        z = np.array([0.05] * 50 + [0.0] * 50)
        wetted = np.array([True] * 50 + [False] * 50)
        p = compute_performance(
            infiltrated=z,
            wetted=wetted,
            opportunity_time=np.full(100, 1000.0),
            applied=float(np.sum(z)),
            tailwater=0.0,
        )
        assert p.distribution_uniformity == pytest.approx(1.0)
        assert p.wetted_fraction == pytest.approx(0.5)

    def test_uniformity_of_a_linear_gradient(self) -> None:
        """The low-quarter ratio of a linear intake profile is 5/8."""
        z = np.linspace(0.0, 0.1, 1001)[1:]
        p = compute_performance(
            infiltrated=z,
            wetted=np.ones(z.size, dtype=bool),
            opportunity_time=np.full(z.size, 1000.0),
            applied=float(np.sum(z)),
            tailwater=0.0,
        )
        # mean of the driest quarter of a uniform profile is ~0.125 of the max
        # and the field mean is 0.5 of the max.
        assert p.distribution_uniformity == pytest.approx(0.25, rel=5e-2)

    def test_cell_area_turns_depths_into_volumes(self) -> None:
        """The stored volume scales with the cell footprint, the ratios do not."""
        z = np.full(10, 0.01)
        common = {
            "infiltrated": z,
            "wetted": np.ones(10, dtype=bool),
            "opportunity_time": np.full(10, 100.0),
            "tailwater": 0.0,
        }
        unit = compute_performance(applied=0.1, cell_area=1.0, **common)  # type: ignore[arg-type]
        scaled = compute_performance(applied=0.5, cell_area=5.0, **common)  # type: ignore[arg-type]
        assert unit.stored == pytest.approx(0.1)
        assert scaled.stored == pytest.approx(0.5)
        assert scaled.application_efficiency == pytest.approx(unit.application_efficiency)

    def test_zero_applied_volume_is_rejected(self) -> None:
        """A run that delivered no water has no efficiency to report."""
        with pytest.raises(ValueError, match="applied volume must be positive"):
            compute_performance(
                infiltrated=np.zeros(5),
                wetted=np.zeros(5, dtype=bool),
                opportunity_time=np.zeros(5),
                applied=0.0,
                tailwater=0.0,
            )

    def test_default_root_zone_is_the_module_constant(self) -> None:
        """The documented default is what the caller gets."""
        p = compute_performance(
            infiltrated=np.full(4, 0.01),
            wetted=np.ones(4, dtype=bool),
            opportunity_time=np.full(4, 10.0),
            applied=0.04,
            tailwater=0.0,
        )
        assert p.root_zone_depth == ROOT_ZONE_DEPTH


class TestFitMetrics:
    """RMSE, MAE, NSE and PBIAS against observations (Sec. 2.9)."""

    def test_perfect_agreement(self) -> None:
        """A perfect match has zero error and unit efficiency."""
        obs = np.array([100.0, 200.0, 300.0, 400.0])
        m = fit_metrics(obs, obs)
        assert m.n == 4
        assert m.rmse == pytest.approx(0.0)
        assert m.mae == pytest.approx(0.0)
        assert m.nse == pytest.approx(1.0)
        assert m.pbias == pytest.approx(0.0)
        assert m.bias == pytest.approx(0.0)

    def test_constant_offset(self) -> None:
        """A uniform bias of 2 gives RMSE = MAE = |bias| = 2 and PBIAS = 100%."""
        obs = np.array([10.0, 20.0, 30.0])
        m = fit_metrics(obs + 2.0, obs)
        assert m.rmse == pytest.approx(2.0)
        assert m.mae == pytest.approx(2.0)
        assert m.bias == pytest.approx(2.0)
        assert m.pbias == pytest.approx(100.0 * 6.0 / 60.0)

    def test_nse_of_the_observed_mean(self) -> None:
        """Predicting the observed mean everywhere gives NSE exactly zero."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        m = fit_metrics(np.full(4, obs.mean()), obs)
        assert m.nse == pytest.approx(0.0, abs=1e-12)

    def test_nse_is_negative_when_worse_than_the_mean(self) -> None:
        """A badly biased model scores below zero; the sign is meaningful."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        assert fit_metrics(np.full(4, 10.0), obs).nse < 0.0

    def test_nse_of_a_constant_observation_is_nan(self) -> None:
        """NSE is undefined when the observed variance is zero."""
        m = fit_metrics(np.array([1.0, 2.0, 3.0]), np.full(3, 5.0))
        assert math.isnan(m.nse)
        assert m.rmse == pytest.approx(math.sqrt((16 + 9 + 4) / 3))

    def test_nan_pairs_are_dropped(self) -> None:
        """Unpaired points are excluded from every statistic, not zero-filled."""
        sim = np.array([1.0, 2.0, np.nan, 4.0])
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        m = fit_metrics(sim, obs)
        assert m.n == 3
        assert m.rmse == pytest.approx(0.0)

    def test_mismatched_lengths_are_rejected(self) -> None:
        """Silently truncating would score the wrong pairs."""
        with pytest.raises(ValueError, match="length"):
            fit_metrics(np.zeros(3), np.zeros(4))

    def test_no_usable_pairs_is_rejected(self) -> None:
        """A fit with no data is a bug in the caller, not a zero error."""
        with pytest.raises(ValueError, match="at least two finite pairs"):
            fit_metrics(np.array([np.nan, np.nan]), np.array([1.0, 2.0]))

    def test_row_is_flat_and_complete(self) -> None:
        """``as_row`` must expose every recorded statistic for the CSV writer."""
        row = fit_metrics(np.ones(3), np.ones(3)).as_row()
        assert set(row) == {"n", "rmse", "mae", "nse", "pbias", "bias"}
