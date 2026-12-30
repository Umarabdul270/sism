# SISM in Google Colab

[`SISM_Colab.ipynb`](SISM_Colab.ipynb) is a ready-to-run Colab version of the
full SISM Python project. It embeds every tracked file from `src/sism` (51
files), reconstructs the package locally, uses the included TOML example, runs
a real simulation, plots the results, and writes the normal SISM output files.

## Open the notebook

[Open SISM_Colab.ipynb in Google Colab](https://colab.research.google.com/github/Umarabdul270/sism/blob/main/colab/SISM_Colab.ipynb)

If you are reviewing an unreleased branch, open the same notebook from that
branch in GitHub and choose **Open in Colab**, or copy the notebook into Colab
and run the setup cell. In the setup cell, set `REPO_REF` to the branch name you
want to install. The default is `main`.

## Run it

1. Open the notebook in Colab and select **Runtime → Run all**.
2. The first cell downloads the public repository's project metadata and examples
   to `/content/sism`. The embedded-source cells then write all 51 files from
   `src/sism` into that directory, verify the writes, and install SISM with its
   runtime dependencies. An internet connection is required for the repository
   setup and dependency installation.
3. The notebook runs a shortened full-hydrodynamic furrow example so that the
   complete workflow finishes quickly. The original files in `examples/` are not
   modified.
4. Results are written below `/content/sism_outputs/`. Use Colab's **Files**
   panel to inspect or download them, or use the optional download cell in the
   notebook.

## What is included

- Every tracked file from the complete `src/sism` package, embedded individually
  in the notebook and reconstructed before installation—not a reduced or mocked
  solver.
- The `sism` command-line interface (`version`, `info`, `validate`, and `run`).
- The Python API for validation, simulation, performance metrics, and output
  export.
- The included example scenarios and the repository's tests.
- Depth, advance, and recession plots, plus CSV and JSON provenance output.

The notebook also contains optional cells for comparing formulations, running
your own uploaded TOML scenario, and running the non-slow test suite. These are
disabled by default so **Run all** remains quick; change their flags to `True`
when you want to execute them.

## Your own scenario

Upload a TOML scenario using the optional custom-scenario cell, or replace the
`scenario` dictionary in the configuration cell. SISM uses SI units: metres,
seconds, cubic metres per second, and metres per second for infiltration rates.
See the repository's [documentation page](../site/index.html#docs) and
[`examples/`](../examples/) for configuration examples.

## Notes

- Colab is a fresh runtime when you restart it. Re-run the setup cell after a
  restart; installed packages and `/content` files are not persistent across
  runtime resets.
- The simulator has known solver limitations, particularly for some zero-inertia
  and level-basin cases. Check the run's mass-balance error and solver messages
  before using results scientifically.
- The Streamlit dashboard and Vercel web app are separate front ends. The Colab
  notebook runs the same underlying model and output contract directly in
  Python.
