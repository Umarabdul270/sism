r"""Irrigation performance indicators and model-fitness metrics.

Two families live here, and they answer different questions.

**Performance** (thesis Sec. 2.10) answers *"how well did this irrigation
event perform?"* — it is a statement about the field, not about the model:

.. math::

    AE = \frac{V_s}{V_a} \qquad \text{(Eq. 2.19)}
    \qquad
    DU = \frac{\bar{Z}_{lq}}{\bar{Z}} \qquad \text{(Eq. 2.20)}
    \qquad
    DP = \frac{V_{dp}}{V_a} \qquad \text{(Eq. 2.26)}
    \qquad
    TL = \frac{V_r}{V_a} \qquad \text{(Eq. 2.28)}

**Fit metrics** (thesis Sec. 2.9) answer *"how well does the model reproduce the
observations?"* — RMSE, MAE, NSE, PBIAS against measured advance/recession.

The distinction matters because the two are easy to confuse in a thesis: a model
can reproduce advance perfectly and still predict a poor AE if the intake
parameters are wrong. They are therefore separate functions with separate
documentation, and ``performance.csv`` and ``error_metrics.csv`` are separate
files.

Definitions used, and why
-------------------------
``V_a``
    Volume applied — the inflow the model actually admitted, taken from the mass
    ledger rather than from the nominal hydrograph, so that a run which failed to
    deliver its inflow cannot report a flattering efficiency.
``V_s``
    Volume stored **in the root zone** — the infiltrated depth at each cell,
    clipped at ``Z_req``, integrated over the wetted width. Water that infiltrates
    deeper than the root zone is not stored for the crop; it is deep percolation.
``V_dp``
    Deep percolation — infiltrated minus stored, i.e. the part of the intake
    above ``Z_req``.
``V_r``
    Tailwater — runoff from the ledger.

The identity ``AE + DP + TL = 1`` therefore holds exactly, which is the check the
tests assert. It holds because the three terms partition ``V_a``; if a run also
loses water to evaporation or to numerical error, ``V_s + V_dp + V_r < V_a`` and
the shortfall is reported explicitly as ``unaccounted`` rather than being folded
into one of the three.

Distribution uniformity uses the low-quarter method: the mean infiltrated depth
of the driest quarter of the field over the field mean. It is computed on the
**wetted** cells only, because including dry corners of a partially advanced
field would report the advance shortfall as non-uniformity of application.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

#: Depth of the effective root zone used to separate storage from deep
#: percolation [m]. 0.5 m is a cereal/vegetable furrow default; the thesis
#: calibration may override it per soil.
ROOT_ZONE_DEPTH = 0.5


@dataclass(frozen=True, slots=True)
class IrrigationPerformance:
    """Standard irrigation performance indicators (thesis Sec. 2.10).

    Attributes
    ----------
    applied
        Volume applied at the inlet [m^3].
    stored
        Volume stored in the root zone [m^3].
    deep_percolation
        Volume infiltrated below the root zone [m^3].
    tailwater
        Volume leaving at the downstream end [m^3].
    unaccounted
        Applied volume not explained by the three terms [m^3]; a numerical
        shortfall, reported rather than absorbed.
    application_efficiency
        ``AE = stored / applied`` [-], Eq. 2.19.
    distribution_uniformity
        ``DU`` by the low-quarter method [-], Eq. 2.20.
    deep_percolation_fraction
        ``DP = deep_percolation / applied`` [-], Eq. 2.26.
    tailwater_fraction
        ``TL = tailwater / applied`` [-], Eq. 2.28.
    mean_infiltrated_depth
        Field-average infiltrated depth over the wetted cells [m].
    low_quarter_depth
        Mean infiltrated depth of the driest quarter [m].
    opportunity_time_mean
        Mean opportunity time over the wetted cells [s].
    wetted_fraction
        Fraction of the field that the water reached [-].
    """

    applied: float
    stored: float
    deep_percolation: float
    tailwater: float
    unaccounted: float
    application_efficiency: float
    distribution_uniformity: float
    deep_percolation_fraction: float
    tailwater_fraction: float
    mean_infiltrated_depth: float
    low_quarter_depth: float
    opportunity_time_mean: float
    wetted_fraction: float
    root_zone_depth: float = ROOT_ZONE_DEPTH
    notes: tuple[str, ...] = field(default=())

    def as_row(self) -> dict[str, float]:
        """Return the indicators as a flat mapping (one ``performance.csv`` row)."""
        return {
            "applied_m3": self.applied,
            "stored_m3": self.stored,
            "deep_percolation_m3": self.deep_percolation,
            "tailwater_m3": self.tailwater,
            "unaccounted_m3": self.unaccounted,
            "application_efficiency": self.application_efficiency,
            "distribution_uniformity": self.distribution_uniformity,
            "deep_percolation_fraction": self.deep_percolation_fraction,
            "tailwater_fraction": self.tailwater_fraction,
            "mean_infiltrated_depth_m": self.mean_infiltrated_depth,
            "low_quarter_depth_m": self.low_quarter_depth,
            "opportunity_time_mean_s": self.opportunity_time_mean,
            "wetted_fraction": self.wetted_fraction,
            "root_zone_depth_m": self.root_zone_depth,
        }


def low_quarter_mean(values: ArrayLike) -> float:
    """Return the mean of the lowest quarter of ``values``.

    Parameters
    ----------
    values
        Non-negative sample; NaNs are ignored.

    Returns
    -------
    float
        Mean of the lowest 25 % of the sample (the low-quarter depth, Eq. 2.20).
        Returns ``0.0`` for an empty or all-NaN sample.

    Notes
    -----
    The low-quarter method uses at least one sample even for a very short array,
    because ``ceil`` of a quarter of three cells is one cell - reporting zero for
    a three-cell field would be worse than reporting its driest cell.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    v = np.sort(v)
    n_low = max(1, int(np.ceil(0.25 * v.size)))
    return float(np.mean(v[:n_low]))


def compute_performance(
    infiltrated: ArrayLike,
    wetted: ArrayLike,
    opportunity_time: ArrayLike,
    applied: float,
    tailwater: float,
    root_zone_depth: float = ROOT_ZONE_DEPTH,
    cell_area: float = 1.0,
) -> IrrigationPerformance:
    """Compute AE, DU, DP and TL for one event.

    Parameters
    ----------
    infiltrated
        Cumulative infiltration depth per cell [m] (``SimulationResult.cumulative_infiltration``).
    wetted
        Boolean mask of cells the water reached.
    opportunity_time
        Opportunity time per cell [s].
    applied
        Volume admitted at the inlet [m^3], from the mass ledger.
    tailwater
        Volume leaving at the downstream end [m^3], from the mass ledger.
    root_zone_depth
        Effective root-zone depth [m]; intake beyond it is deep percolation.
    cell_area
        Surface area represented by one cell [m^2] (``dx * wetted width``), used
        to turn the depth column into volumes. Default ``1.0`` reproduces the
        per-unit-area form of the equations, which is what the thesis writes.

    Returns
    -------
    IrrigationPerformance
        Indicators plus the volumes they were derived from.

    Notes
    -----
    The intake column is a **depth** at each cell; the ledger books **volumes**.
    Multiplying by ``cell_area`` is therefore not cosmetic: without it ``AE``
    compares a sum of depths in metres against a volume in cubic metres and the
    ratio is meaningless. The default of ``1.0`` keeps the equations in their
    per-unit-area form for tests and for any caller that works per unit area.
    """
    z = np.asarray(infiltrated, dtype=np.float64)
    wet = np.asarray(wetted, dtype=bool)
    tau = np.asarray(opportunity_time, dtype=np.float64)

    if applied <= 0.0:
        raise ValueError("applied volume must be positive; the run delivered no water")

    z_wet = z[wet] if np.any(wet) else np.array([], dtype=np.float64)
    mean_depth = float(np.mean(z_wet)) if z_wet.size else 0.0
    low_quarter = low_quarter_mean(z_wet)
    uniformity = float(low_quarter / mean_depth) if mean_depth > 0.0 else 0.0

    # Stored water is the intake up to the root zone; everything above it is
    # deep percolation. Both are computed on the same cells, so the partition is
    # exact and AE + DP + TL = 1 whenever nothing else is lost.
    stored_depth = np.minimum(z_wet, root_zone_depth)
    percolated_depth = np.maximum(z_wet - root_zone_depth, 0.0)

    stored = float(np.sum(stored_depth)) * cell_area
    percolated = float(np.sum(percolated_depth)) * cell_area
    unaccounted = float(applied - stored - percolated - tailwater)

    return IrrigationPerformance(
        applied=float(applied),
        stored=stored,
        deep_percolation=percolated,
        tailwater=float(tailwater),
        unaccounted=unaccounted,
        application_efficiency=stored / applied,
        distribution_uniformity=uniformity,
        deep_percolation_fraction=percolated / applied,
        tailwater_fraction=float(tailwater) / applied,
        mean_infiltrated_depth=mean_depth,
        low_quarter_depth=low_quarter,
        opportunity_time_mean=float(np.mean(tau[wet])) if np.any(wet) else 0.0,
        wetted_fraction=float(np.mean(wet)) if wet.size else 0.0,
        root_zone_depth=root_zone_depth,
    )


@dataclass(frozen=True, slots=True)
class FitMetrics:
    """Goodness-of-fit statistics for simulated vs observed series.

    Attributes
    ----------
    n
        Number of paired observations.
    rmse
        Root mean square error, in the units of the data.
    mae
        Mean absolute error, in the units of the data.
    nse
        Nash-Sutcliffe efficiency [-]; 1 is perfect, 0 is no better than using
        the observed mean, negative is worse than the observed mean.
    pbias
        Percent bias [%]; positive means the model over-predicts.
    bias
        Mean(simulated - observed), in the units of the data.
    """

    n: int
    rmse: float
    mae: float
    nse: float
    pbias: float
    bias: float

    def as_row(self) -> dict[str, float]:
        """Return the statistics as a flat mapping (one ``error_metrics.csv`` row)."""
        return {
            "n": float(self.n),
            "rmse": self.rmse,
            "mae": self.mae,
            "nse": self.nse,
            "pbias": self.pbias,
            "bias": self.bias,
        }


def fit_metrics(simulated: ArrayLike, observed: ArrayLike) -> FitMetrics:
    """Return RMSE, MAE, NSE and PBIAS for paired series (thesis Sec. 2.9).

    Parameters
    ----------
    simulated
        Simulated values.
    observed
        Observed values, same length.

    Returns
    -------
    FitMetrics
        The statistics.

    Raises
    ------
    ValueError
        If the series differ in length or fewer than two pairs remain.

    Notes
    -----
    Pairs containing a NaN are dropped, not zero-filled: in an advance comparison
    a cell that the model never wetted has *no* advance time, and treating that
    as zero would reward a model for failing to reach the end of the field.

    NSE is returned as ``nan`` when the observed variance is zero, because the
    denominator is then zero and no finite value is meaningful. Reporting ``nan``
    is more honest than reporting a large number.
    """
    s = np.asarray(simulated, dtype=np.float64).ravel()
    o = np.asarray(observed, dtype=np.float64).ravel()
    if s.size != o.size:
        raise ValueError(f"series must be the same length; got {s.size} and {o.size}")
    keep = np.isfinite(s) & np.isfinite(o)
    s, o = s[keep], o[keep]
    if s.size < 2:
        raise ValueError("need at least two finite pairs to compute fit statistics")

    residual = s - o
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    variance = float(np.sum((o - np.mean(o)) ** 2))
    nse = float(1.0 - np.sum(residual**2) / variance) if variance > 0.0 else float("nan")
    denominator = float(np.sum(o))
    pbias = 100.0 * float(np.sum(residual)) / denominator if denominator != 0.0 else float("nan")

    return FitMetrics(
        n=int(s.size),
        rmse=rmse,
        mae=mae,
        nse=nse,
        pbias=pbias,
        bias=float(np.mean(residual)),
    )
