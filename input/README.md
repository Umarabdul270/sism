# Input templates (thesis Sec. 3.3.3)

Five CSV contracts, one field event per directory:

- `geometry.csv`
- `infiltration.csv`
- `inflow.csv`
- `boundary.csv`
- `control.csv`

The loader in `sism.infrastructure.inputs` accepts either the original
`key,value` sheets or a header plus one data row (the wide layout used by these
templates). `inflow.csv` is a `time_s,q_m3s` series. Values are SI unless a
column explicitly says `_mm`; infiltration observations in millimetres are
converted at the input boundary.

The TOML scenario form in `examples/` is equivalent and preferred for sweeps.
`sism validate` and `sism run` accept either route. Missing files, missing keys,
non-numeric values, non-monotonic hydrographs, and negative discharges are
reported by name.

Optional spatial infiltration is supplied with `spatial_field` in the infiltration
sheet or TOML. Its CSV needs a `multiplier` (or `factor`) column and either a
zero-based `cell` column, an `x_m` column, or row-ordered values for every cell.
A multiplier of one preserves the homogeneous model; other positive values scale
that cell's infiltration rate and cumulative depth.

`control.csv` may include `dt_max_s`. Set it to `1.0` to impose the proposal's
maximum step; leaving it absent preserves the solver's verified adaptive control.
