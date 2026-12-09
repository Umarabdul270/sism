"""Streamlit review dashboard for the SISM zero-inertia repair.

Reads the artifacts baked by ``dashboard/build_data.py`` and renders them. It never
runs a simulation on page load, so the app starts instantly; the numbers shown are
files on disk that the model wrote through its own output contract.

Run from the repository root:

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import content  # noqa: E402
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "data"

#: Order the scenarios appear in, and how each regime is coloured. Colour follows
#: the regime, never the scenario, so the same formulation is always the same hue.
REGIME_COLOUR = {
    "zero_inertia": "#c1440e",
    "full_hd": "#1b6ca8",
}
REGIME_LABEL = {"zero_inertia": "zero-inertia", "full_hd": "full HD"}

PAIRS = [
    ("furrow", "Furrow, 120 m", "furrow"),
    ("border", "Border, 150 m", "border"),
    ("basin", "Basin, level", "basin"),
]


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_index() -> list[dict]:
    """Read the scenario index written by the bake script."""
    path = DATA / "index.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_summary(key: str) -> dict:
    """Read one scenario's scalar summary."""
    return json.loads((DATA / key / "summary.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_depths(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(times, x, depth_matrix)`` for one scenario."""
    directory = DATA / key
    summary = load_summary(key)
    depths = np.load(directory / "depth_matrix.npy")
    x = np.load(directory / "x.npy")
    return np.asarray(summary["times"], dtype=float), x, depths


@st.cache_data(show_spinner=False)
def load_advance(key: str) -> pd.DataFrame:
    """Return ``advance_recession.csv`` with blanks read as NaN."""
    return pd.read_csv(DATA / key / "advance_recession.csv")


@st.cache_data(show_spinner=False)
def load_infiltration(key: str) -> pd.DataFrame:
    """Return ``infiltration_profiles.csv``."""
    return pd.read_csv(DATA / key / "infiltration_profiles.csv")


@st.cache_data(show_spinner=False)
def load_diagnostic(key: str) -> pd.DataFrame:
    """Return ``diagnostic.csv``: the per-step numerical health record."""
    return pd.read_csv(DATA / key / "diagnostic.csv")


@st.cache_data(show_spinner=False)
def load_ledger(key: str) -> pd.DataFrame:
    """Return ``mass_ledger.csv``."""
    return pd.read_csv(DATA / key / "mass_ledger.csv")


def summary_for(index: list[dict], prefix: str, regime: str) -> dict | None:
    """Return the summary record for a ``(case, regime)`` pair, if baked."""
    for record in index:
        if record["key"] == f"{prefix}_{'zi' if regime == 'zero_inertia' else 'fh'}":
            return record
    return None


def depth_figure(prefix: str, label: str) -> go.Figure:
    """Water-surface profiles, zero-inertia solid, full HD dashed."""
    figure = go.Figure()
    for regime in ("full_hd", "zero_inertia"):
        record = summary_for(load_index(), prefix, regime)
        if record is None:
            continue
        times, x, depths = load_depths(record["key"])
        dash = "solid" if regime == "zero_inertia" else "dash"
        for k, t in enumerate(times):
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=depths[k],
                    mode="lines",
                    line={"color": REGIME_COLOUR[regime], "width": 2, "dash": dash},
                    opacity=0.35 + 0.65 * (k + 1) / len(times),
                    name=f"{REGIME_LABEL[regime]} t={t:.0f}s",
                    showlegend=k in (0, len(times) // 2, len(times) - 1),
                    legendgroup=regime,
                    hovertemplate="x=%{x:.1f} m<br>depth=%{y:.4f} m<extra></extra>",
                )
            )
    figure.update_layout(
        title=f"{label} - flow depth at each snapshot",
        xaxis_title="distance along run [m]",
        yaxis_title="flow depth [m]",
        height=430,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        legend={"orientation": "h", "y": -0.2},
    )
    return figure


def advance_figure(prefix: str, label: str) -> go.Figure:
    """Advance and recession curves for both formulations."""
    figure = go.Figure()
    for regime in ("full_hd", "zero_inertia"):
        record = summary_for(load_index(), prefix, regime)
        if record is None:
            continue
        frame = load_advance(record["key"])
        colour = REGIME_COLOUR[regime]
        figure.add_trace(
            go.Scatter(
                x=frame["x_m"],
                y=frame["advance_time_s"],
                mode="lines",
                line={"color": colour, "width": 3},
                name=f"{REGIME_LABEL[regime]} advance",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=frame["x_m"],
                y=frame["recession_time_s"],
                mode="lines",
                line={"color": colour, "width": 2, "dash": "dot"},
                name=f"{REGIME_LABEL[regime]} recession",
            )
        )
    figure.update_layout(
        title=f"{label} - advance (solid) and recession (dotted)",
        xaxis_title="distance along run [m]",
        yaxis_title="time [s]",
        height=430,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        legend={"orientation": "h", "y": -0.2},
    )
    return figure


def ledger_figure(prefix: str, label: str) -> go.Figure:
    """Volume balance terms side by side for the two formulations."""
    terms = ["inflow_m3", "storage_change_m3", "infiltrated_m3", "runoff_m3", "numerical_m3"]
    figure = go.Figure()
    for regime in ("full_hd", "zero_inertia"):
        record = summary_for(load_index(), prefix, regime)
        if record is None:
            continue
        ledger = record["ledger"]
        # ``numerical_m3`` is often exactly zero, which a log axis cannot show;
        # plot it on the linear axis as-is and let the table carry the exact value.
        figure.add_trace(
            go.Bar(
                name=REGIME_LABEL[regime],
                x=terms,
                y=[ledger.get(term, float("nan")) for term in terms],
                marker_color=REGIME_COLOUR[regime],
                text=[f"{ledger.get(term, 0.0):.4g}" for term in terms],
                textposition="outside",
            )
        )
    figure.update_layout(
        title=f"{label} - mass ledger terms [m3]",
        yaxis_title="volume [m3]",
        height=430,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        barmode="group",
        legend={"orientation": "h", "y": -0.2},
    )
    return figure


def step_figure(prefix: str, label: str) -> go.Figure:
    """Step size and wet-cell count over the event - the cost, made visible."""
    figure = go.Figure()
    for regime in ("full_hd", "zero_inertia"):
        record = summary_for(load_index(), prefix, regime)
        if record is None:
            continue
        frame = load_diagnostic(record["key"])
        figure.add_trace(
            go.Scatter(
                x=frame["t_s"],
                y=frame["dt_s"],
                mode="lines",
                line={"color": REGIME_COLOUR[regime], "width": 2},
                name=f"{REGIME_LABEL[regime]} dt",
            )
        )
    figure.update_layout(
        title=f"{label} - time step actually taken",
        xaxis_title="time [s]",
        yaxis_title="dt [s]",
        yaxis_type="log",
        height=380,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        legend={"orientation": "h", "y": -0.25},
    )
    return figure


# --------------------------------------------------------------------------- page
index = load_index()

st.title("Zero-inertia repair review")
st.caption(content.SUBTITLE)
st.markdown(content.INTRO)

if not index:
    st.error(
        "No baked artifacts found. Run `python3 dashboard/build_data.py` from the "
        "repository root, then reload this page."
    )
    st.stop()

st.subheader("Headline numbers")
columns = st.columns(4)
worst = max(index, key=lambda r: abs(r["ledger"]["relative_error"]))
columns[0].metric("Scenarios baked", f"{len(index)}")
columns[1].metric(
    "Worst mass-balance error",
    f"{worst['ledger']['relative_error']:.1e}",
    help=f"{worst['label']}: |residual| / inflow. The run is trustworthy only when small.",
)
basin = summary_for(index, "basin", "zero_inertia")
columns[2].metric(
    "Basin cells wetted",
    f"{basin['n_wet']}/{basin['n_cells']}" if basin else "n/a",
    help="Was 1 cell before the repair.",
)
cost = [
    (r["label"], r["wall_seconds"], r["n_steps"], r["n_cells"])
    for r in index
    if r["regime"] == "zero_inertia"
]
columns[3].metric(
    "Zero-inertia steps",
    f"{sum(c[2] for c in cost):,}",
    help="Total steps over the three zero-inertia scenarios. This is the cost, not the error.",
)

tabs = st.tabs(
    ["Profiles", "Mass balance", "Performance", "Cost", "What was wrong", "Limitation", "Method"]
)

with tabs[0]:
    choice = st.radio("Case", [p[1] for p in PAIRS], horizontal=True, label_visibility="collapsed")
    prefix, label, _ = next(p for p in PAIRS if p[1] == choice)
    record_zi = summary_for(index, prefix, "zero_inertia")
    record_fh = summary_for(index, prefix, "full_hd")
    if record_zi:
        st.info(record_zi["note"])
    st.plotly_chart(depth_figure(prefix, label), width="stretch")
    st.plotly_chart(advance_figure(prefix, label), width="stretch")
    if record_zi and record_fh:
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Cells wetted - zero-inertia",
            f"{record_zi['n_wet']}/{record_zi['n_cells']}",
        )
        c2.metric("Cells wetted - full HD", f"{record_fh['n_wet']}/{record_fh['n_cells']}")
        c3.metric(
            "Advance reach - zero-inertia",
            f"{record_zi['advance_max']:.0f} s" if record_zi["advance_max"] else "n/a",
            help="Time at which the last wetted cell was reached.",
        )
        st.caption(
            "Depth is the flow depth in the section, so a furrow and a border are not "
            "comparable by eye - only within a case."
        )
        st.warning(content.FRONT_CAVEAT, icon="⚠️")
        infiltration = load_infiltration(record_zi["key"])
        with st.expander("Cumulative infiltration and opportunity time (zero-inertia)"):
            st.dataframe(infiltration, width="stretch", height=260)

with tabs[1]:
    st.markdown(
        "Every run books the terms it cannot explain. `numerical_m3` is the volume the "
        "dry-cell floor manufactured - reporting it is what makes a non-conservative run "
        "*visible* instead of merely plausible. `relative_error` is |residual| / inflow."
    )
    rows = []
    for record in index:
        ledger = record["ledger"]
        rows.append(
            {
                "scenario": record["label"],
                "inflow": ledger["inflow_m3"],
                "storage change": ledger["storage_change_m3"],
                "infiltrated": ledger["infiltrated_m3"],
                "runoff": ledger["runoff_m3"],
                "numerical": ledger["numerical_m3"],
                "residual": ledger["residual_m3"],
                "relative error": ledger["relative_error"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {
                "inflow": "{:.6f}",
                "storage change": "{:.6f}",
                "infiltrated": "{:.6f}",
                "runoff": "{:.6f}",
                "numerical": "{:.2e}",
                "residual": "{:.2e}",
                "relative error": "{:.2e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    choice = st.radio(
        "Ledger chart",
        [p[1] for p in PAIRS],
        horizontal=True,
        label_visibility="collapsed",
        key="ledger_case",
    )
    prefix, label, _ = next(p for p in PAIRS if p[1] == choice)
    st.plotly_chart(ledger_figure(prefix, label), width="stretch")
    st.markdown("#### The numbers that changed")
    st.table(
        pd.DataFrame(
            content.BEFORE_AFTER, columns=["measurement", "before (v0.6.0)", "after (v0.6.1)"]
        )
    )

with tabs[2]:
    st.markdown(
        "Irrigation performance indicators (thesis Sec. 2.10). `AE + DP + TL = 1` whenever "
        "nothing is otherwise lost; `unaccounted` is the shortfall and is expected to be "
        "small but non-zero because the root-zone partition and the ledger book different "
        "volumes."
    )
    rows = []
    for record in index:
        row = {"scenario": record["label"]}
        row.update(record["performance"])
        rows.append(row)
    frame = pd.DataFrame(rows)
    keep = [
        "scenario",
        "applied",
        "stored",
        "tailwater",
        "application_efficiency",
        "distribution_uniformity",
        "deep_percolation_fraction",
        "tailwater_fraction",
        "wetted_fraction",
    ]
    st.dataframe(
        frame[[c for c in keep if c in frame.columns]].style.format(
            {
                "applied": "{:.4f}",
                "stored": "{:.4f}",
                "tailwater": "{:.4f}",
                "application_efficiency": "{:.4f}",
                "distribution_uniformity": "{:.4f}",
                "deep_percolation_fraction": "{:.4f}",
                "tailwater_fraction": "{:.4f}",
                "wetted_fraction": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "DU is computed on wetted cells only, so a run that wets a third of the field is not "
        "penalised for the dry two-thirds - read it beside `wetted_fraction`."
    )

with tabs[3]:
    st.markdown(content.LIMITATION)
    rows = [
        {
            "scenario": r["label"],
            "wall clock [s]": r["wall_seconds"],
            "steps": r["n_steps"],
            "cells": r["n_cells"],
            "s per simulated second": r["wall_seconds"] / r["t_end"],
        }
        for r in index
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    choice = st.radio(
        "Step history",
        [p[1] for p in PAIRS],
        horizontal=True,
        label_visibility="collapsed",
        key="cost_case",
    )
    prefix, label, _ = next(p for p in PAIRS if p[1] == choice)
    st.plotly_chart(step_figure(prefix, label), width="stretch")
    with st.expander("Per-step diagnostics (zero-inertia furrow)"):
        st.dataframe(load_diagnostic("furrow_zi"), width="stretch", height=280)

with tabs[4]:
    for item in content.ROOT_CAUSES:
        with st.expander(f"**{item['defect']}**", expanded=True):
            st.markdown(f"**Symptom.** {item['symptom']}")
            st.markdown(f"**Cause.** {item['cause']}")
            st.markdown(f"**Fix.** {item['fix']}")
    st.subheader("Three more defects, found while in here")
    st.caption("Each one had been hiding the others.")
    for title, detail in content.BONUS_FIXES:
        st.markdown(f"- {title} - {detail}")

with tabs[5]:
    st.markdown(content.LIMITATION)

with tabs[6]:
    st.markdown(content.METHOD)
    st.markdown("#### Scenario index")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "key": r["key"],
                    "label": r["label"],
                    "regime": r["regime"],
                    "cells": r["n_cells"],
                    "dx [m]": r["dx"],
                    "t_end [s]": r["t_end"],
                    "steps": r["n_steps"],
                }
                for r in index
            ]
        ),
        width="stretch",
        hide_index=True,
    )
