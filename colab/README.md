# SISM in Google Colab

[`SISM_Colab.ipynb`](SISM_Colab.ipynb) is a ready-to-run Colab version of the
full SISM Python project. It contains executable notebook cells for all **50
Python files** from the canonical root `src/sism`, plus the empty `py.typed`
marker (**51 files total**). The source runs in memory; the notebook does not
clone the repository, install SISM, create SISM `.py` files, or use the legacy
`site/src/sism` copy.

## Open the notebook

[Open SISM_Colab.ipynb in Google Colab](https://colab.research.google.com/github/Umarabdul270/sism/blob/main/colab/SISM_Colab.ipynb)

If you are reviewing an unreleased branch, open the notebook from that branch in
GitHub and choose **Open in Colab**, or copy it into Colab. The source is embedded
in the notebook itself, so no `REPO_REF` setting is needed.

## Run it

1. Open the notebook in Colab and select **Runtime → Run all**.
2. The first code cell installs only SISM's runtime dependencies from PyPI. An
   internet connection is required for dependency installation unless they are
   already available.
3. A custom `%%sism_module` cell magic executes each source file in its own
   in-memory module namespace. Cells are ordered so internal imports are
   available when needed. No SISM source files are written to disk.
4. The notebook validates an embedded copy of the furrow example, runs a
   shortened full-hydrodynamic simulation, plots the results, and writes the
   normal SISM data outputs below `/content/sism_outputs/`.
5. Use Colab's **Files** panel to inspect or download the CSV/JSON outputs, or
   enable the optional download cell.

## What is included

- Every tracked file from `src/sism`: 50 executable Python module cells and one
  empty `py.typed` marker cell.
- An in-memory `sism` package, not a reduced or mocked solver.
- The Typer CLI (`version`, `info`, and optionally `run`), invoked in process.
- The Python API for validation, simulation, performance metrics, and output
  export.
- An embedded TOML example, depth/advance/recession plots, and CSV/JSON
  provenance output.
- A research-proposal alignment section with executable contract checks for the
  Drive document, calibration, spatial infiltration, scenario APIs, and the
  field-input templates. See `../docs/research_proposal_assessment.md` for the
  requirements matrix and the limitations that still require field data.

Optional cells for formulation comparison, custom TOML upload, the original CLI
example, and an in-memory smoke check are disabled by default so **Run all**
remains quick. Enable them by changing their flags to `True`.

## Your own scenario

Upload a TOML scenario using the optional custom-scenario cell, or replace the
`scenario` dictionary in the configuration cell. SISM uses SI units: metres,
seconds, cubic metres per second, and metres per second for infiltration rates.
See the repository's [documentation page](../site/index.html#docs) and
[`examples/`](../examples/) for configuration examples.

## Notes

- Colab is a fresh runtime when you restart it. Re-run all cells after a restart;
  in-memory modules and installed dependencies are not persistent.
- Numba JIT remains enabled. Only Numba's optional disk cache is disabled because
  in-memory modules do not have a source-file cache locator.
- The simulator has known solver limitations, particularly for some zero-inertia
  and level-basin cases. Check the run's mass-balance error and solver messages
  before using results scientifically.
- The Streamlit dashboard and Vercel web app are separate front ends. This
  notebook runs the same underlying model and output contract directly in
  Python.
