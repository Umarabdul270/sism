"""Inspect runs written to runs/, or upload a run folder produced elsewhere."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import latest_runs, page_setup  # noqa: E402

page_setup("Run history")

CONTRACT = [
    "advance_recession.csv",
    "depth_profiles.csv",
    "infiltration_profiles.csv",
    "performance.csv",
    "error_metrics.csv",
    "diagnostic.csv",
    "mass_ledger.csv",
]

st.title("Run history")
st.caption(
    "Every run this dashboard writes lands in `runs/<event>-<id>/` with the full output "
    "contract and a manifest recording the configuration digest. This page reads those "
    "files back - it does not re-run anything."
)

uploaded = st.file_uploader(
    "Upload a run folder (zip) written by `sism run` on another machine",
    type="zip",
    help="The archive should contain the seven output CSVs and optionally run_manifest.json.",
)

runs = latest_runs(limit=50)
if not runs and uploaded is None:
    st.info(
        "No runs in `runs/` yet. Run an event on the **Run a simulation** page, or run "
        "`sism run examples/border_free.toml --out runs/my-run` from a terminal."
    )
    st.stop()

if uploaded is not None:
    target = Path("runs") / f"uploaded-{uploaded.name.removesuffix('.zip')}"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(uploaded.read())) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if name in CONTRACT or name == "run_manifest.json":
                (target / name).write_bytes(archive.read(member))
    st.success(f"Extracted the contract files into `{target}`.")
    directory = target
else:
    labels = [f"{r.get('run_id', '?')}  ({r.get('events', ['?'])[0]})" for r in runs]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "run": r.get("run_id", "?"),
                    "regime": r.get("config", {}).get("regime", "?"),
                    "event": r.get("config", {}).get("name", "?"),
                    "sism": r.get("sism_version", "?"),
                    "commit": (r.get("git_commit") or "")[:8],
                    "written (UTC)": r.get("created_utc", "")[:19],
                }
                for r in runs
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    choice = st.selectbox("Run", labels)
    directory = Path(runs[labels.index(choice)]["_dir"])

present = [name for name in CONTRACT if (directory / name).is_file()]
missing = [name for name in CONTRACT if name not in present]
st.markdown(f"**Directory** `{directory}`")
if missing:
    st.warning(f"Missing from the contract: {', '.join(missing)}")

manifest_path = directory / "run_manifest.json"
if manifest_path.is_file():
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with st.expander("Manifest and provenance", expanded=False):
        st.json(manifest)

tabs = st.tabs(["Ledger", "Performance", "Profiles", "Advance", "Diagnostics", "Raw files"])

if "mass_ledger.csv" in present:
    with tabs[0]:
        ledger = pd.read_csv(directory / "mass_ledger.csv")
        st.dataframe(ledger, width="stretch", hide_index=True)
        rel = ledger.loc[ledger["term"] == "relative_error", "volume_m3"]
        if not rel.empty:
            value = float(rel.iloc[0])
            if value <= 1e-3:
                st.success(f"Balance closed: relative error {value:.2e}.")
            else:
                st.error(
                    f"Balance did NOT close: relative error {value:.2e}. Look at the "
                    "`numerical_m3` row - that is the volume the floor manufactured."
                )

if "performance.csv" in present:
    with tabs[1]:
        perf = pd.read_csv(directory / "performance.csv")
        st.dataframe(perf, width="stretch", hide_index=True)

if "depth_profiles.csv" in present:
    with tabs[2]:
        frame = pd.read_csv(directory / "depth_profiles.csv")
        times = sorted(frame["t_s"].unique())
        chosen = st.select_slider("Snapshot [s]", options=times, value=times[-1])
        sub = frame[frame["t_s"] == chosen]
        figure = go.Figure(
            go.Scatter(
                x=sub["x_m"],
                y=sub["depth_m"],
                mode="lines",
                line={"color": "#1b6ca8", "width": 3},
                fill="tozeroy",
            )
        )
        figure.update_layout(
            xaxis_title="distance [m]",
            yaxis_title="depth [m]",
            height=400,
            margin={"l": 10, "r": 10, "t": 20, "b": 10},
        )
        st.plotly_chart(figure, width="stretch")

if "advance_recession.csv" in present:
    with tabs[3]:
        adv = pd.read_csv(directory / "advance_recession.csv")
        figure = go.Figure()
        figure.add_trace(go.Scatter(x=adv["x_m"], y=adv["advance_time_s"], name="advance"))
        figure.add_trace(
            go.Scatter(
                x=adv["x_m"], y=adv["recession_time_s"], name="recession", line={"dash": "dot"}
            )
        )
        figure.update_layout(
            xaxis_title="distance [m]",
            yaxis_title="time [s]",
            height=400,
            margin={"l": 10, "r": 10, "t": 20, "b": 10},
        )
        st.plotly_chart(figure, width="stretch")

if "diagnostic.csv" in present:
    with tabs[4]:
        diag = pd.read_csv(directory / "diagnostic.csv")
        figure = go.Figure(go.Scatter(x=diag["t_s"], y=diag["dt_s"], mode="lines"))
        figure.update_layout(
            xaxis_title="time [s]",
            yaxis_title="dt [s]",
            yaxis_type="log",
            height=360,
            margin={"l": 10, "r": 10, "t": 20, "b": 10},
        )
        st.plotly_chart(figure, width="stretch")
        st.dataframe(diag, width="stretch", height=260)

with tabs[5]:
    for name in present:
        with st.expander(f"{name} ({(directory / name).stat().st_size:,} bytes)"):
            st.download_button(
                f"Download {name}",
                data=(directory / name).read_bytes(),
                file_name=name,
                mime="text/csv",
                key=f"dl-{name}",
            )
