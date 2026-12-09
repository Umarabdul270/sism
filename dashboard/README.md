# SISM dashboard

A Streamlit front end for the simulator. Two things live here:

* **the application UI** - build an event, run it, compare formulations, inspect runs;
* **the repair review** - baked evidence for the S4.1 zero-inertia work.

## Run it

```bash
pip install "streamlit>=1.40"          # not a package dependency; the dashboard is a tool
python3 dashboard/build_data.py        # once, ~90 s: bakes the review page's artifacts
streamlit run dashboard/Home.py
```

## Pages

| page | what it does |
|---|---|
| **Home** | overview, formulation table, recent runs |
| **Run a simulation** | the full Scenario builder: field, soil, water, numerics. Validates through `SimulationConfig`, runs, writes the seven-file contract to `runs/`, and shows profiles, advance/recession, ledger, performance, step history and the files |
| **Compare regimes** | the same event under every formulation that can honour its boundaries, with an outcome table and overlaid profiles |
| **Run history** | reopen any run in `runs/`, or upload a run folder zipped from elsewhere |
| **Repair review** | the S4.1 zero-inertia evidence, from baked artifacts |

## The one rule

**The UI never computes physics.** Every number shown comes from `run_simulation` or
from a file the model wrote through its own output writers. The app cannot display a
figure the model did not produce.

That rule exists because of a bug it caught: the first version of *Run a simulation*
derived final storage as `inflow - infiltration - runoff` instead of from the state.
That re-derives the ledger from itself, so the page reported a mass-balance error of
1.4e-15 while the `mass_ledger.csv` it had just written said 2.7e-04. Both numbers
were on screen one page apart. Storage now comes from `sum(area(y)) * dx`, and the
written file agrees with the screen to the last digit.

The solver capabilities used to grey out impossible pairings are mirrored in
`common.py` for the selector only. The authoritative check is in the run driver, so a
drift there produces a rejected run, never a wrong one.

## Files

```
dashboard/
  Home.py              entry point (streamlit run dashboard/Home.py)
  common.py            shared helpers, capability table, run lookup
  build_data.py        bakes the review page's scenarios
  content.py           review narrative and measured numbers
  app.py               the review page standalone (same view as page 4)
  pages/               the application pages
  data/                baked artifacts for the review page (gitignored)
```

`runs/` is written by the UI and gitignored; it holds the same output contract the
`sism run` CLI produces.

## What is not here

Calibration, sensitivity analysis and a field-data import wizard are S6/S7 in the
development plan and are not written. The UI says so rather than offering a button
that does nothing.
