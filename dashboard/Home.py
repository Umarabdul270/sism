"""SISM dashboard - entry point.

Run from the repository root:

    streamlit run dashboard/Home.py

Pages
-----
``1_Run_a_simulation``   build an event, run it, and see the results immediately
``2_Compare_regimes``    the same event under every formulation that can honour it
``3_Run_history``        inspect any run this UI has written, or upload one
``4_Repair_review``      the S4.1 zero-inertia evidence (baked artifacts)
"""

from __future__ import annotations

import streamlit as st

from common import latest_runs, page_setup

page_setup("Overview")

st.title("SISM - Surface Irrigation Simulation Model")
st.caption("Field-scale surface irrigation simulator | Aliyu Salisu Ibrahim, ABU Zaria")

left, right = st.columns([3, 2])

with left:
    st.markdown("""
Run one irrigation event, change the formulation, and look at what came out - in the
browser, without touching a TOML file or a CSV.

**What this app is.** A thin front end over the same `run_simulation` call the `sism`
CLI makes, writing the identical seven-file output contract into `runs/`. It computes
no hydraulics of its own, so a number you see here is a number the model produced.

**What it is not.** A calibration or sensitivity tool. Those are S6/S7 in the
development plan and are not written yet; this app says so on the page rather than
offering a button that does nothing.
""")

    st.info(
        "**Start here.** Build a furrow, border or basin in *Run a simulation* and press "
        "Run. A 120 m furrow at `dx = 2 m` finishes in about a second; the shipped "
        "examples in `examples/` take up to half a minute.",
        icon="▶️",
    )

with right:
    st.subheader("Formulations")
    st.markdown("""
| regime | momentum | cost |
|---|---|---|
| `full_hd` | complete Saint-Venant, Rusanov flux, SSP-RK2 | slowest, most complete |
| `zero_inertia` | surface gradient balanced by friction, Newton solve | fast, backwater-capable |
| `kinematic_wave` | gravity balanced by friction | fastest, no backwater |
| `volume_balance` | Lewis-Milne integral, no profile | seconds, advance/recession only |

A formulation declares which boundaries it can represent. The app greys out a pairing
the solver cannot honour - a kinematic wave cannot reflect off a blocked end - instead
of producing a plausible wrong answer.
""")

st.divider()

runs = latest_runs(limit=6)
if runs:
    st.subheader("Recent runs")
    rows = []
    for record in runs:
        cfg = record.get("config", {})
        rows.append(
            {
                "run": record.get("run_id", "?"),
                "regime": cfg.get("regime", "?"),
                "event": cfg.get("name", "?"),
                "sism": record.get("sism_version", "?"),
                "written (UTC)": record.get("created_utc", "")[:19],
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(f"{len(runs)} most recent of the runs in `runs/`. Open *Run history* for the rest.")
else:
    st.subheader("Recent runs")
    st.caption(
        "No runs yet. `runs/` is empty - start with *Run a simulation* and one will "
        "appear here with its manifest and output files."
    )

st.divider()
with st.expander("Where the evidence for the zero-inertia repair lives"):
    st.markdown(
        "The S4.1 work - the diverging Picard iteration, the stalled basin front, and the "
        "Newton solve that replaced the sweep - has its own page under **Repair review**, "
        "built from baked simulation artifacts rather than screenshots."
    )
