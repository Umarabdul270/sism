"""Build, validate, run and inspect one irrigation event."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    REGIME_COLOUR,
    REGIME_LABEL,
    RUNS,
    compatible_regimes,
    page_setup,
    storage_now as storage_from_result,
    summarise,
)


def _wet_count(path: Path) -> int:
    """Return the number of cells the run wetted, from the written contract."""
    frame = pd.read_csv(path / "advance_recession.csv")
    return int(frame["wetted"].sum())


page_setup("Run a simulation")

st.title("Run a simulation")
st.caption(
    "Everything below is validated by the model's own `SimulationConfig` before it runs. "
    "An invalid combination is rejected with the model's message, not a generic error."
)

# --------------------------------------------------------------------------- form
with st.form("scenario"):
    st.subheader("1 - Field")
    c1, c2, c3, c4 = st.columns(4)
    case = c1.selectbox("Case", ["Furrow", "Border", "Basin"])
    length = c2.number_input("Length of run [m]", 5.0, 2000.0, 120.0, step=10.0)
    width = c3.number_input(
        "Unit width [m]",
        0.1,
        200.0,
        0.75 if case == "Furrow" else 6.0,
        step=0.25,
        help="Furrow spacing for a furrow, bed width for a border or basin.",
    )
    manning = c4.number_input("Manning n [s/m^(1/3)]", 0.005, 0.2, 0.04, step=0.005, format="%.3f")

    c5, c6, c7 = st.columns(3)
    if case == "Basin":
        slope = 0.0
        c5.number_input("Slope [m/m]", 0.0, 0.0, 0.0, disabled=True, help="A basin must be level.")
        section = "rectangular"
        c6.text_input("Section", "rectangular", disabled=True)
        side_slope = 0.5
    else:
        slope = c5.number_input("Bed slope [m/m]", 0.0, 0.05, 0.002, step=0.0005, format="%.4f")
        section = c6.selectbox("Section", ["triangular", "rectangular"], index=0)
        side_slope = c7.number_input(
            "Side slope z [H:V]", 0.1, 5.0, 0.5, step=0.1, disabled=section != "triangular"
        )

    st.subheader("2 - Soil")
    d1, d2, d3, d4 = st.columns(4)
    soil = d1.selectbox(
        "Infiltration model",
        ["kostiakov_lewis", "kostiakov", "green_ampt", "swartzendruber"],
    )
    if soil == "kostiakov_lewis":
        k = d2.number_input("k [m/s^a]", 1e-9, 1e-3, 2.5e-5, format="%.2e")
        a = d3.number_input("a [-]", 0.05, 0.95, 0.45, step=0.05)
        i_s = d4.number_input("i_s [m/s]", 0.0, 1e-4, 4.0e-7, format="%.2e")
        soil_params = {"k": k, "a": a, "i_s": i_s}
    elif soil == "kostiakov":
        k = d2.number_input("k [m/s^a]", 1e-9, 1e-3, 2.5e-5, format="%.2e")
        a = d3.number_input("a [-]", 0.05, 0.95, 0.45, step=0.05)
        soil_params = {"k": k, "a": a}
        d4.empty()
    elif soil == "green_ampt":
        ks = d2.number_input("ks [m/s]", 1e-9, 1e-4, 2.5e-6, format="%.2e")
        psi = d3.number_input("psi [m]", 0.01, 1.0, 0.15, step=0.01)
        dtheta = d4.number_input("dtheta [-]", 0.01, 0.6, 0.25, step=0.01)
        soil_params = {"ks": ks, "psi": psi, "dtheta": dtheta}
    else:
        ks = d2.number_input("ks [m/s]", 1e-9, 1e-4, 2.0e-6, format="%.2e")
        ss = d3.number_input("ss [-]", 1e-6, 1.0, 1e-3, format="%.2e")
        as_ = d4.number_input("as [-]", 0.001, 1.0, 0.05, step=0.01)
        soil_params = {"ks": ks, "ss": ss, "as": as_}

    st.subheader("3 - Water and boundaries")
    e1, e2, e3, e4 = st.columns(4)
    q_in = e1.number_input(
        "Inflow [m3/s]", 1e-6, 1.0, 0.0015 if case == "Furrow" else 0.02, format="%.5f"
    )
    inflow_kind = e2.selectbox("Hydrograph", ["constant_q", "cutback"])
    if inflow_kind == "cutback":
        cutback_time = e3.number_input("Cutback at [s]", 1.0, 1e5, 240.0, step=10.0)
        cutback_factor = e4.slider("Cutback factor [-]", 0.05, 1.0, 0.4, step=0.05)
    else:
        cutback_time = None
        cutback_factor = None
        e3.empty()
        e4.empty()

    f1, f2, f3 = st.columns(3)
    downstream = f1.selectbox(
        "Downstream",
        ["free_outflow", "blocked", "basin"],
        index=2 if case == "Basin" else 0,
    )
    cutoff = f2.number_input("Inflow cutoff [s]", 1.0, 1e5, 300.0, step=30.0)
    t_end = f3.number_input("End time [s]", 2.0, 1e5, 600.0, step=60.0)

    st.subheader("4 - Numerics")
    g1, g2, g3, g4 = st.columns(4)
    dx = g1.number_input("dx [m]", 0.1, 20.0, 2.0, step=0.5)
    cfl = g2.slider("Courant number [-]", 0.05, 0.9, 0.4, step=0.05)
    scheme = g3.selectbox("Time integration", ["ssp_rk2", "euler"])
    output_interval = g4.number_input("Snapshot interval [s]", 1.0, 1e5, 100.0, step=10.0)

    allowed = compatible_regimes(downstream, inflow_kind)
    regime = st.selectbox(
        "Formulation",
        allowed,
        index=allowed.index("zero_inertia") if "zero_inertia" in allowed else 0,
        format_func=lambda r: REGIME_LABEL[r],
        help="Only formulations that can honour the chosen boundaries are listed.",
    )
    root_zone = st.number_input(
        "Effective root-zone depth [m]",
        0.05,
        5.0,
        1.0,
        step=0.1,
        help="Intake beyond this depth is counted as deep percolation (AE / DP split).",
    )

    submitted = st.form_submit_button("Run simulation", type="primary")

if f"{downstream}" == "blocked" and case == "Basin":
    st.warning("A basin is enclosed on all sides; the downstream condition is ignored.")

# --------------------------------------------------------------------------- run
if submitted:
    from sism.application.outputs import write_all
    from sism.application.runner import run_simulation
    from sism.domain.solvers.runner import DivergenceError
    from sism.infrastructure.config import SimulationConfig
    from sism.infrastructure.manifest import build_manifest, write_manifest

    payload = {
        "name": f"{case.lower()}_{regime}",
        "regime": regime,
        "geometry": {
            "length": float(length),
            "width": float(width),
            "slope": float(slope),
            "section": section,
            "params": {"z": float(side_slope)} if section == "triangular" else {},
            "manning_n": float(manning),
        },
        "infiltration": {"kind": soil, "params": soil_params},
        "inflow": {"kind": inflow_kind, "q_in": float(q_in)},
        "boundary": {
            "upstream": inflow_kind,
            "downstream": downstream,
            "cutoff_time": float(cutoff),
        },
        "numerics": {
            "dx": float(dx),
            "cfl": float(cfl),
            "t_end": float(t_end),
            "output_interval": float(output_interval),
            "scheme": scheme,
        },
    }
    if inflow_kind == "cutback":
        payload["inflow"]["cutback_time"] = float(cutback_time)
        payload["inflow"]["cutback_factor"] = float(cutback_factor)

    try:
        cfg = SimulationConfig.model_validate(payload)
    except ValueError as exc:
        st.error("**Rejected by the configuration validator.**")
        st.code(str(exc), language="text")
        st.caption("This is the model's own validation, reported unchanged. Nothing was run.")
        st.stop()

    with st.spinner(
        f"Running {REGIME_LABEL[regime]} - {cfg.n_cells} cells to {cfg.numerics.t_end:g} s ..."
    ):
        try:
            started = time.perf_counter()
            result = run_simulation(cfg)
            wall = time.perf_counter() - started
        except DivergenceError as exc:
            st.error(f"**The run diverged.** {exc}")
            st.caption(
                "No output was written. A diverged run is reported, never saved as a "
                "successful one."
            )
            st.stop()
        except ValueError as exc:
            st.error(f"**The run was rejected.** {exc}")
            st.stop()

        summary, performance = summarise(result, cfg, float(root_zone))

        # The final storage must come from the **state**, not from the ledger. An
        # earlier version derived it as inflow - infiltration - runoff, which
        # re-derives the ledger from itself and reports a perfect balance that the
        # written mass_ledger.csv then contradicts (2.7e-04 against a reported
        # 1.4e-15). ``summarise`` already computed it from the section area.
        storage_now = storage_from_result(result)

        from uuid import uuid4

        directory = RUNS / f"{cfg.name}-{uuid4().hex[:8]}"
        write_all(
            result,
            directory,
            cfg=cfg,
            root_zone_depth=float(root_zone),
            error_metrics=None,
            storage_now=storage_now,
        )
        manifest = build_manifest(cfg.model_dump(mode="json"), run_id=directory.name)
        write_manifest(manifest, directory)

    st.session_state["last_run"] = {
        "cfg": cfg.model_dump(mode="json"),
        "directory": str(directory),
        "insights": {
            "wall": wall,
            "summary": summary,
            "performance": performance,
            "regime": regime,
            "n_cells": cfg.n_cells,
            "n_steps": len(result.diagnostics),
        },
    }

outcome = st.session_state.get("last_run")
if outcome is None:
    st.stop()

# --------------------------------------------------------------------------- results
from sism.infrastructure.config import SimulationConfig  # noqa: E402

cfg = SimulationConfig.model_validate(outcome["cfg"])
insights = outcome["insights"]
directory = Path(outcome["directory"])
st.divider()
st.subheader("Result")

closed = insights["summary"]["relative_error"] <= cfg.numerics.mass_balance_tol
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Wall clock", f"{insights['wall']:.1f} s")
m2.metric("Cells", f"{insights['n_cells']}")
m3.metric("Steps", f"{insights['n_steps']:,}")
m4.metric("Cells wetted", f"{_wet_count(directory)}/{insights['n_cells']}")
m5.metric(
    "Mass balance",
    f"{insights['summary']['relative_error']:.1e}",
    delta="closed" if closed else "OUTSIDE TOLERANCE",
    delta_color="normal" if closed else "inverse",
    help="|residual| / inflow. The run is trustworthy only when this is small.",
)

if not closed:
    st.error(
        "The balance did not close within `mass_balance_tol`. The output files were still "
        "written, and `mass_ledger.csv` names the term that broke it - usually "
        "`numerical_m3`, the water the dry-cell floor manufactured."
    )

tab_profile, tab_advance, tab_ledger, tab_perf, tab_steps, tab_files = st.tabs(
    [
        "Depth profiles",
        "Advance and recession",
        "Mass ledger",
        "Performance",
        "Step history",
        "Files",
    ]
)

with tab_profile:
    frame = pd.read_csv(directory / "depth_profiles.csv")
    times = sorted(frame["t_s"].unique())
    chosen = st.select_slider("Snapshot time [s]", options=times, value=times[len(times) // 2])
    sub = frame[frame["t_s"] == chosen]
    figure = go.Figure(
        go.Scatter(
            x=sub["x_m"],
            y=sub["depth_m"],
            mode="lines",
            line={"color": REGIME_COLOUR.get(insights["regime"], "#333"), "width": 3},
            fill="tozeroy",
            hovertemplate="x=%{x:.1f} m<br>depth=%{y:.4f} m<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Flow depth at t = {chosen:g} s",
        xaxis_title="distance along run [m]",
        yaxis_title="flow depth [m]",
        height=420,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
    )
    st.plotly_chart(figure, width="stretch")

with tab_advance:
    adv = pd.read_csv(directory / "advance_recession.csv")
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=adv["x_m"],
            y=adv["advance_time_s"],
            mode="lines",
            name="advance",
            line={"color": REGIME_COLOUR.get(insights["regime"], "#333"), "width": 3},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=adv["x_m"],
            y=adv["recession_time_s"],
            mode="lines",
            name="recession",
            line={
                "color": REGIME_COLOUR.get(insights["regime"], "#333"),
                "width": 2,
                "dash": "dot",
            },
        )
    )
    figure.update_layout(
        title="Advance (solid) and recession (dotted)",
        xaxis_title="distance along run [m]",
        yaxis_title="time [s]",
        height=420,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "A cell counts as wetted once its area exceeds the dry-cell floor. On a coarse "
        "grid the flux smears a thin precursor film ahead of the real front, so read the "
        "advance curve at a meaningful depth rather than at the floor."
    )

with tab_ledger:
    ledger = pd.read_csv(directory / "mass_ledger.csv")
    st.dataframe(ledger, width="stretch", hide_index=True)
    st.caption(
        "`numerical_m3` is the volume the dry-cell floor manufactured. It is reported "
        "rather than hidden, so a non-conservative run is visible."
    )

with tab_perf:
    perf = insights["performance"]
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "Application efficiency",
        f"{perf['application_efficiency']:.1%}",
        help="Stored in the root zone / applied.",
    )
    p2.metric(
        "Distribution uniformity",
        f"{perf['distribution_uniformity']:.1%}",
        help="Low-quarter mean / mean depth, on wetted cells only.",
    )
    p3.metric(
        "Deep percolation",
        f"{perf['deep_percolation_fraction']:.1%}",
        help="Intake past the root zone / applied.",
    )
    p4.metric(
        "Tailwater",
        f"{perf['tailwater_fraction']:.1%}",
        help="Left at the downstream end / applied.",
    )
    st.dataframe(
        pd.DataFrame([{"indicator": k, "value": v} for k, v in perf.items()]),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"AE + DP + TL = {perf['application_efficiency'] + perf['deep_percolation_fraction'] + perf['tailwater_fraction']:.4f}. "
        f"Wetted fraction of the run is {perf['wetted_fraction']:.1%}; DU is computed on "
        "wetted cells, so read the two together."
    )

with tab_steps:
    diag = pd.read_csv(directory / "diagnostic.csv")
    figure = go.Figure(
        go.Scatter(
            x=diag["t_s"],
            y=diag["dt_s"],
            mode="lines",
            line={"color": REGIME_COLOUR.get(insights["regime"], "#333"), "width": 2},
        )
    )
    figure.update_layout(
        title="Time step taken over the event",
        xaxis_title="time [s]",
        yaxis_title="dt [s]",
        yaxis_type="log",
        height=380,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
    )
    st.plotly_chart(figure, width="stretch")
    with st.expander("Per-step diagnostics"):
        st.dataframe(diag, width="stretch", height=300)

with tab_files:
    st.markdown(f"Written to `{directory.relative_to(directory.parents[1])}`")
    files = sorted(p.name for p in directory.iterdir() if p.is_file())
    st.dataframe(
        pd.DataFrame(
            [{"file": name, "bytes": (directory / name).stat().st_size} for name in files]
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download depth_profiles.csv",
        data=(directory / "depth_profiles.csv").read_bytes(),
        file_name="depth_profiles.csv",
        mime="text/csv",
    )
