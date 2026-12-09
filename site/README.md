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
