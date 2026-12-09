"""Run one event under every formulation that can honour it, and compare."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    REGIME_COLOUR,
    REGIME_LABEL,
    compatible_regimes,
    page_setup,
)

page_setup("Compare regimes")

st.title("Compare formulations")
st.caption(
    "The same event, run under every formulation that can honour its boundaries. The "
    "differences you see are the momentum closure and nothing else - the wetting/drying, "
    "infiltration and ledger machinery is shared by all four."
)

c1, c2, c3, c4 = st.columns(4)
case = c1.selectbox("Case", ["Furrow", "Border"])
length = c2.number_input("Length [m]", 10.0, 500.0, 120.0, step=10.0)
q_in = c3.number_input("Inflow [m3/s]", 1e-5, 1.0, 0.0015, format="%.5f")
cutoff = c4.number_input("Inflow cutoff [s]", 10.0, 1e4, 300.0, step=30.0)

d1, d2, d3, d4 = st.columns(4)
t_end = d1.number_input("End time [s]", 20.0, 1e4, 600.0, step=60.0)
dx = d2.number_input("dx [m]", 0.5, 10.0, 2.0, step=0.5)
manning = d3.number_input("Manning n", 0.005, 0.2, 0.04, step=0.005, format="%.3f")
downstream = d4.selectbox("Downstream", ["free_outflow", "blocked"])

base = {
    "geometry": {
        "length": float(length),
        "width": 0.75 if case == "Furrow" else 6.0,
        "slope": 0.002,
        "section": "triangular" if case == "Furrow" else "rectangular",
        "params": {"z": 0.5} if case == "Furrow" else {},
        "manning_n": float(manning),
    },
    "infiltration": {"kind": "kostiakov_lewis", "params": {"k": 2.5e-5, "a": 0.45, "i_s": 4e-7}},
    "inflow": {"kind": "constant_q", "q_in": float(q_in)},
    "boundary": {"upstream": "constant_q", "downstream": downstream, "cutoff_time": float(cutoff)},
    "numerics": {
        "dx": float(dx),
        "cfl": 0.4,
        "t_end": float(t_end),
        "output_interval": float(max(t_end / 6.0, 1.0)),
    },
}

regimes = compatible_regimes(downstream, "constant_q")
st.caption(
    f"These boundaries allow: {', '.join(REGIME_LABEL[r] for r in regimes)}. "
    "A kinematic wave or volume balance cannot reflect off a blocked end, so that pairing "
    "is excluded rather than quietly approximated."
)

if st.button("Run all", type="primary"):
    from sism.application.runner import run_simulation
    from sism.domain.solvers.runner import DivergenceError
    from sism.infrastructure.config import SimulationConfig

    rows: list[dict] = []
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    progress = st.progress(0.0, text="starting")
    for i, regime in enumerate(regimes):
        progress.progress(i / len(regimes), text=f"running {REGIME_LABEL[regime]} ...")
        payload = {**base, "regime": regime, "name": f"compare_{regime}"}
        started = time.perf_counter()
        try:
            result = run_simulation(SimulationConfig.model_validate(payload))
        except DivergenceError as exc:
            rows.append(
                {
                    "formulation": REGIME_LABEL[regime],
                    "outcome": "DIVERGED",
                    "note": str(exc)[:70],
                    "wall_s": time.perf_counter() - started,
                }
            )
            continue
        wall = time.perf_counter() - started
        storage = float(np.sum(result.setup.section.area(result.depths[-1])) * result.setup.dx)
        summary = result.ledger.summary(storage)
        advance = np.asarray(result.advance_time, dtype=float)
        curves[regime] = (np.asarray(result.setup.x), np.asarray(result.depths), advance)
        rows.append(
            {
                "formulation": REGIME_LABEL[regime],
                "outcome": "closed" if summary["relative_error"] <= 1e-3 else "balance fail",
                "wall_s": wall,
                "steps": len(result.diagnostics),
                "wetted": int(np.isfinite(advance).sum()),
                "reach_m": (
                    float(np.nanmax(np.asarray(result.setup.x)[np.isfinite(advance)]))
                    if np.any(np.isfinite(advance))
                    else 0.0
                ),
                "numerical_m3": summary["numerical_m3"],
                "relative_error": summary["relative_error"],
            }
        )
    progress.progress(1.0, text="done")
    st.session_state["compare"] = {"rows": rows, "curves": curves, "t_end": float(t_end)}

state = st.session_state.get("compare")
if not state:
    st.info("Press **Run all** to compare. A 120 m event at `dx = 2 m` takes a few seconds.")
    st.stop()

st.divider()
st.subheader("Outcome")
frame = pd.DataFrame(state["rows"])
st.dataframe(
    frame.style.format(
        {
            "wall_s": "{:.2f}",
            "numerical_m3": "{:.2e}",
            "relative_error": "{:.2e}",
            "reach_m": "{:.1f}",
        }
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    "`numerical_m3` is the volume the dry-cell floor manufactured; it is the column to "
    "check before believing any other difference between the formulations."
)

curves = state["curves"]
if curves:
    st.subheader("Depth profiles")
    times = np.asarray(next(iter(curves.values()))[1]).shape[0]
    k = st.slider("Snapshot index", 0, times - 1, times - 1)
    figure = go.Figure()
    for regime, (x, depths, _) in curves.items():
        figure.add_trace(
            go.Scatter(
                x=x,
                y=depths[k],
                mode="lines",
                name=REGIME_LABEL[regime],
                line={"color": REGIME_COLOUR.get(regime, "#333"), "width": 3},
            )
        )
    figure.update_layout(
        xaxis_title="distance along run [m]",
        yaxis_title="flow depth [m]",
        height=430,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "y": -0.25},
    )
    st.plotly_chart(figure, width="stretch")

    st.subheader("Advance curves")
    figure = go.Figure()
    for regime, (x, _, advance) in curves.items():
        figure.add_trace(
            go.Scatter(
                x=x,
                y=advance,
                mode="lines",
                name=REGIME_LABEL[regime],
                line={"color": REGIME_COLOUR.get(regime, "#333"), "width": 3},
            )
        )
    figure.update_layout(
        xaxis_title="distance along run [m]",
        yaxis_title="advance time [s]",
        height=400,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "y": -0.25},
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Read the advance curves where the depth is meaningful, not at the wetting front: "
        "a coarse grid lets the numerical flux smear a thin film ahead of the true front, "
        "and that film wets cells the water has not really reached."
    )
