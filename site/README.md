# SISM static site

Static presentation of results computed by the SISM solver (v0.7.0).
Built by [`web/build_site.py`](../web/build_site.py), which reads the solver's
own output contract from `dashboard/data/` and writes `site/data/runs.json`.

`index.html` is a self-contained static artifact (no framework, no build step,
no external requests). Vercel serves it as plain static files.

## Pages

Single page, five tabs: Overview, Depth profiles, Compare formulations, Mass ledger,
Development cost.

## What is deliberately shown, not hidden

Three of the six stored runs carry a status flag on this site:
`furrow_fh` is flagged invalid (80% of its inflow is booked as volume manufactured by
the dry-cell floor), `basin_fh` carries a 17% artefact, `basin_zi` stops before its end
time. See `diagnose()` in `web/build_site.py` for the exact test and thresholds.

## Rebuild

From the repository root:

```bash
python dashboard/build_data.py   # regenerates dashboard/data/ from the solver
python web/build_site.py         # regenerates site/data/runs.json
```

## Vercel deployment

Use the repository-root `vercel.json` with `site` as the project root and `.` as
the output directory. Enable **Include files outside the root directory in the
Build Step** so the functions can include the canonical `src/sism/**` package.
The existing `/api/*` routes then serve the handlers in `site/api/*` directly;
this keeps the web API and CLI on the same solver code.

Do not restore the legacy `site/vercel.json` or the `site/src/sism` import paths:
that copy is not the canonical package and would omit current solver changes.
