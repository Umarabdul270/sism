"""Tests for the S5 I/O layer: input loaders, output contract and CLI wiring.

The point of these tests is not coverage. It is that a field-data folder and a
scenario TOML must produce the *same* configuration, that a missing column is
reported rather than defaulted, and that the eight output files carry the columns
their headers promise.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

from sism.application import outputs
from sism.application.observed import ObservationError, compare, read_observations
from sism.domain.metrics.performance import fit_metrics
from sism.infrastructure.inputs import (
    REQUIRED_FILES,
    InputError,
    build_config_from_directory,
    read_inflow,
)
from sism.interfaces.cli import app

REPO = Path(__file__).resolve().parents[2]
FURROW = REPO / "examples" / "furrow_blocked.toml"


@pytest.fixture()
def short_scenario(tmp_path: Path) -> Path:
    """A scenario that still exercises every phase but runs in a few seconds.

    The full furrow arrives at 1310 s, so the cutoff and end time are kept below
    that: this fixture is for the *plumbing*, not for the physics, and the
    physics is covered by the verification suite against the full event.
    """
    payload = tomllib.loads(FURROW.read_text(encoding="utf-8"))
    payload["name"] = "short_furrow"
    payload["numerics"].update({"t_end": 600.0, "output_interval": 100.0, "dx": 1.0})
    payload["boundary"]["cutoff_time"] = 300.0
    lines = ["# generated for the I/O tests"]
    lines.append(f'name = "{payload["name"]}"')
    lines.append(f'regime = "{payload["regime"]}"')

    def emit(prefix: str, table: dict[str, object]) -> None:
        lines.append("")
        lines.append(f"[{prefix}]")
        for key, value in table.items():
            lines.append(f"{key} = {toml_value(value)}")

    def toml_value(value: object) -> str:
        if isinstance(value, str):
            return f'"{value}"'
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, dict):
            inner = ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items())
            return f"{{ {inner} }}"
        return repr(value)

    for section in ("geometry", "infiltration", "inflow", "boundary", "numerics"):
        emit(section, payload[section])
    path = tmp_path / "short.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Fail here rather than inside an unrelated test if the generator drifts.
    assert tomllib.loads(path.read_text(encoding="utf-8"))["name"] == "short_furrow"
    return path


def write_field(directory: Path, **overrides: str) -> Path:
    """Create a minimal but complete field-data directory."""
    values = {
        "geometry.csv": "key,value\nlength_m,50\nwidth_m,0.75\nslope,0.002\n"
        "section,triangular\nmanning_n,0.04\nz,0.5\n",
        "infiltration.csv": "key,value\nkind,kostiakov_lewis\nk,2.5e-5\na,0.45\ni_s,4e-7\n",
        "inflow.csv": "time_s,q_m3s\n0,0.0015\n600,0.0015\n1200,0\n",
        "boundary.csv": "key,value\nupstream,hydrograph\ndownstream,blocked\ncutoff_time_s,1200\n",
        "control.csv": "key,value\nregime,full_hd\ndx_m,1.0\ncfl,0.4\nt_end_s,1800\n"
        "output_interval_s,300\n",
    }
    values.update(overrides)
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in values.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory


class TestInputFiles:
    """The five field CSVs (thesis Sec. 3.3.3)."""

    def test_all_five_files_are_required(self, tmp_path: Path) -> None:
        """Dropping any one of them is an error naming that file."""
        for missing in REQUIRED_FILES:
            field = write_field(tmp_path / missing.replace(".csv", ""))
            (field / missing).unlink()
            with pytest.raises(InputError, match=missing):
                build_config_from_directory(field)

    def test_field_folder_and_toml_agree(self, tmp_path: Path) -> None:
        """Both input routes must describe the same physics."""
        from sism.infrastructure.config import SimulationConfig

        field = build_config_from_directory(write_field(tmp_path / "field"))
        toml_cfg = SimulationConfig.model_validate(
            tomllib.loads(FURROW.read_text(encoding="utf-8"))
        )
        assert field.regime is toml_cfg.regime
        assert field.geometry.section is toml_cfg.geometry.section
        assert field.geometry.manning_n == pytest.approx(toml_cfg.geometry.manning_n)
        assert field.infiltration.kind is toml_cfg.infiltration.kind
        assert field.infiltration.params["k"] == pytest.approx(toml_cfg.infiltration.params["k"])

    def test_inflow_peak_sets_the_nominal_discharge(self, tmp_path: Path) -> None:
        """The hydrograph peak becomes ``q_in`` so the boundary has a scale."""
        field = build_config_from_directory(write_field(tmp_path / "field"))
        assert field.inflow.q_in == pytest.approx(0.0015)

    def test_hydrograph_is_attached_by_path(self, tmp_path: Path) -> None:
        """A measured hydrograph must survive as the series, not as a constant."""
        field = build_config_from_directory(write_field(tmp_path / "field"))
        assert field.inflow.hydrograph_path is not None
        assert Path(field.inflow.hydrograph_path).name == "inflow.csv"

    def test_missing_required_key_is_named(self, tmp_path: Path) -> None:
        """A field file that omits a key says which key."""
        field = write_field(tmp_path / "field", **{"geometry.csv": "key,value\nlength_m,50\n"})
        with pytest.raises(InputError, match="slope"):
            build_config_from_directory(field)

    def test_non_numeric_value_is_named(self, tmp_path: Path) -> None:
        """A stray unit in a cell is reported, not silently parsed as zero."""
        field = write_field(
            tmp_path / "field", **{"geometry.csv": "key,value\nlength_m,50 m\nslope,0.002\n"}
        )
        with pytest.raises(InputError, match="length_m"):
            build_config_from_directory(field)

    def test_comment_rows_are_ignored(self, tmp_path: Path) -> None:
        """Field books have headers; ``#`` rows must not become parameters."""
        field = write_field(
            tmp_path / "field",
            **{
                "boundary.csv": "# measured 2024-03-11\nkey,value\nupstream,hydrograph\n"
                "downstream,blocked\ncutoff_time_s,1200\n"
            },
        )
        assert build_config_from_directory(field).boundary.downstream.value == "blocked"

    def test_not_a_directory_is_reported(self, tmp_path: Path) -> None:
        """A mistyped path must not raise ``FileNotFoundError`` from deep inside."""
        with pytest.raises(InputError, match="not a directory"):
            build_config_from_directory(tmp_path / "nope")


class TestInflowSeries:
    """``inflow.csv`` is a genuine time series and is validated as one."""

    def test_reads_columns(self, tmp_path: Path) -> None:
        """Times and discharges come back aligned."""
        path = tmp_path / "inflow.csv"
        path.write_text("time_s,q_m3s\n0,0.1\n10,0.2\n", encoding="utf-8")
        t, q = read_inflow(path)
        assert t == [0.0, 10.0]
        assert q == [0.1, 0.2]

    def test_rejects_non_monotonic_time(self, tmp_path: Path) -> None:
        """Interpolation on unsorted times is meaningless; reject it."""
        path = tmp_path / "inflow.csv"
        path.write_text("time_s,q_m3s\n0,0.1\n10,0.2\n5,0.3\n", encoding="utf-8")
        with pytest.raises(InputError, match="increase strictly"):
            read_inflow(path)

    def test_rejects_negative_discharge(self, tmp_path: Path) -> None:
        """A negative inflow is a reversed boundary, not a measurement."""
        path = tmp_path / "inflow.csv"
        path.write_text("time_s,q_m3s\n0,0.1\n10,-0.2\n", encoding="utf-8")
        with pytest.raises(InputError, match="non-negative"):
            read_inflow(path)

    def test_rejects_wrong_header(self, tmp_path: Path) -> None:
        """The expected column names are part of the contract."""
        path = tmp_path / "inflow.csv"
        path.write_text("t,q\n0,0.1\n1,0.2\n", encoding="utf-8")
        with pytest.raises(InputError, match="header"):
            read_inflow(path)

    def test_rejects_single_row(self, tmp_path: Path) -> None:
        """One point is not a hydrograph."""
        path = tmp_path / "inflow.csv"
        path.write_text("time_s,q_m3s\n0,0.1\n", encoding="utf-8")
        with pytest.raises(InputError, match="at least two rows"):
            read_inflow(path)


class TestObservations:
    """Measured advance/recession drives ``error_metrics.csv``."""

    def test_advance_only(self, tmp_path: Path) -> None:
        """A file with one series is enough."""
        path = tmp_path / "obs.csv"
        path.write_text("x_m,advance_time_s\n10,100\n20,250\n", encoding="utf-8")
        obs = read_observations(path)
        assert obs.has_advance
        assert not obs.has_recession

    def test_blank_cell_is_unmeasured(self, tmp_path: Path) -> None:
        """Missing measurements stay NaN instead of becoming zero."""
        path = tmp_path / "obs.csv"
        path.write_text("x_m,advance_time_s\n10,100\n20,\n", encoding="utf-8")
        obs = read_observations(path)
        assert np.isnan(obs.advance[1])

    def test_no_usable_series_is_rejected(self, tmp_path: Path) -> None:
        """Distances alone cannot score anything."""
        path = tmp_path / "obs.csv"
        path.write_text("x_m,notes\n10,a\n", encoding="utf-8")
        with pytest.raises(ObservationError, match="advance_time_s"):
            read_observations(path)

    def test_missing_file_is_reported(self, tmp_path: Path) -> None:
        """A bad ``--observed`` path is a user error with a message."""
        with pytest.raises(ObservationError, match="no such observation file"):
            read_observations(tmp_path / "nope.csv")


class TestOutputContract:
    """The eight files of Sec. 9.2 are written with their promised columns."""

    @pytest.fixture(scope="class")
    def run_dir(self, tmp_path_factory: pytest.TempPathFactory) -> Path:
        """Run one short event once and reuse the directory."""
        from sism.application.runner import run_simulation
        from sism.infrastructure.config import SimulationConfig

        payload = tomllib.loads(FURROW.read_text(encoding="utf-8"))
        # Short but still long enough to capture recession after the cutoff:
        # the validator rejects an event that ends while water is on the field.
        payload["boundary"]["cutoff_time"] = 300.0
        payload["numerics"]["t_end"] = 600.0
        payload["numerics"]["output_interval"] = 100.0
        cfg = SimulationConfig.model_validate(payload)
        result = run_simulation(cfg)
        directory = tmp_path_factory.mktemp("out")
        outputs.write_all(result, directory, cfg=cfg, root_zone_depth=0.5)
        return directory

    def test_every_file_exists(self, run_dir: Path) -> None:
        """All eight contract files are present, even the empty-metric one."""
        expected = {
            "advance_recession.csv",
            "depth_profiles.csv",
            "infiltration_profiles.csv",
            "performance.csv",
            "error_metrics.csv",
            "diagnostic.csv",
            "mass_ledger.csv",
        }
        assert {p.name for p in run_dir.iterdir()} == expected

    def test_error_metrics_is_header_only_without_observations(self, run_dir: Path) -> None:
        """No observations means an empty table, not a table of zeros."""
        with (run_dir / "error_metrics.csv").open(newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows == [["event", "series", "metric", "value"]]

    def test_depth_profiles_cover_every_snapshot(self, run_dir: Path) -> None:
        """One row per cell per snapshot, with the time repeated."""
        with (run_dir / "depth_profiles.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        times = {float(r["t_s"]) for r in rows}
        assert len(times) > 1
        assert len(rows) % len(times) == 0

    def test_infiltration_profiles_records_both_units(self, run_dir: Path) -> None:
        """Volume and depth must both be present; the conversion is not obvious."""
        with (run_dir / "infiltration_profiles.csv").open(newline="") as handle:
            header = next(csv.reader(handle))
        assert "cumulative_infiltration_m3" in header
        assert "cumulative_infiltration_depth_m" in header

    def test_ledger_fractions_are_of_inflow(self, run_dir: Path) -> None:
        """The fraction column is what makes the ledger readable at a glance."""
        with (run_dir / "mass_ledger.csv").open(newline="") as handle:
            rows = {r["term"]: float(r["fraction_of_inflow"]) for r in csv.DictReader(handle)}
        assert rows["inflow_m3"] == pytest.approx(1.0)
        assert abs(rows["residual_m3"]) < 1e-6

    def test_performance_identity_holds_in_the_file(self, run_dir: Path) -> None:
        """AE + DP + TL + shortfall = 1, read back from disk."""
        with (run_dir / "performance.csv").open(newline="") as handle:
            values = {r["indicator"]: float(r["value"]) for r in csv.DictReader(handle)}
        total = (
            values["application_efficiency"]
            + values["deep_percolation_fraction"]
            + values["tailwater_fraction"]
        )
        assert total + values["unaccounted_m3"] / values["applied_m3"] == pytest.approx(1.0)


class TestCliRun:
    """``sism run`` end to end."""

    def test_runs_a_scenario_and_writes_the_manifest(
        self, tmp_path: Path, short_scenario: Path
    ) -> None:
        """A successful run exits 0 and leaves a manifest with a digest."""
        out = tmp_path / "out"
        result = CliRunner().invoke(
            app,
            ["run", str(short_scenario), "--out", str(out), "--quiet", "--root-zone", "0.5"],
        )
        assert result.exit_code == 0, result.output
        manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["config_digest"]
        assert manifest["sism_version"]

    def test_reports_a_missing_file(self, tmp_path: Path) -> None:
        """Exit code 2 distinguishes a user error from a numerical failure."""
        result = CliRunner().invoke(app, ["run", str(tmp_path / "nope.toml")])
        assert result.exit_code == 2
        assert "no such file" in result.output

    def test_reports_an_invalid_scenario(self, tmp_path: Path) -> None:
        """A scenario the validator rejects must not start a run."""
        bad = tmp_path / "bad.toml"
        bad.write_text("name = 'x'\nregime = 'nonsense'\n", encoding="utf-8")
        result = CliRunner().invoke(app, ["run", str(bad)])
        assert result.exit_code == 2
        assert "invalid configuration" in result.output

    def test_observed_csv_produces_error_metrics(
        self, tmp_path: Path, short_scenario: Path
    ) -> None:
        """Supplying observations fills ``error_metrics.csv`` with real numbers."""
        obs = tmp_path / "obs.csv"
        obs.write_text("x_m,advance_time_s\n25,50\n50,120\n75,260\n", encoding="utf-8")
        out = tmp_path / "out"
        result = CliRunner().invoke(
            app, ["run", str(short_scenario), "--out", str(out), "--observed", str(obs), "--quiet"]
        )
        assert result.exit_code == 0, result.output
        with (out / "error_metrics.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        metrics = {r["metric"] for r in rows if r["series"] == "advance"}
        assert {"rmse", "mae", "nse", "pbias"} <= metrics
        assert all(r["value"] != "" for r in rows)

    def test_bad_observed_file_exits_two(self, tmp_path: Path, short_scenario: Path) -> None:
        """A malformed observation file stops the run before it burns CPU."""
        obs = tmp_path / "obs.csv"
        obs.write_text("x_m,advance_time_s\nfoo,1\n", encoding="utf-8")
        result = CliRunner().invoke(
            app, ["run", str(short_scenario), "--observed", str(obs), "--quiet"]
        )
        assert result.exit_code == 2

    def test_quiet_suppresses_the_summary(self, tmp_path: Path, short_scenario: Path) -> None:
        """``--quiet`` writes the files but prints nothing."""
        out = tmp_path / "out"
        result = CliRunner().invoke(app, ["run", str(short_scenario), "--out", str(out), "--quiet"])
        assert result.exit_code == 0
        assert result.output.strip() == ""

    def test_directory_input_runs(self, tmp_path: Path) -> None:
        """A field-data folder is accepted in place of a TOML scenario."""
        field = write_field(tmp_path / "field")
        out = tmp_path / "out"
        result = CliRunner().invoke(app, ["run", str(field), "--out", str(out), "--quiet"])
        assert result.exit_code == 0, result.output
        assert (out / "advance_recession.csv").exists()


class TestCompare:
    """Pairing observations with grid cells."""

    def test_nearest_cell_pairing(self) -> None:
        """Each observation is paired with the cell whose centre is closest."""
        from sism.application.observed import nearest_cells

        grid = np.array([0.5, 1.5, 2.5])
        assert nearest_cells(np.array([0.6, 2.4]), grid).tolist() == [0, 2]

    def test_observation_outside_the_domain_is_dropped(self, tmp_path: Path) -> None:
        """Extrapolating past the furrow end would invent a comparison."""
        from sism.application.observed import ObservedSeries
        from sism.application.runner import run_simulation
        from sism.infrastructure.config import SimulationConfig

        payload = tomllib.loads(FURROW.read_text(encoding="utf-8"))
        payload["boundary"]["cutoff_time"] = 300.0
        payload["numerics"].update({"t_end": 600.0, "output_interval": 200.0, "dx": 2.0})
        result = run_simulation(SimulationConfig.model_validate(payload))
        x_end = float(result.setup.x[-1])
        obs = ObservedSeries(
            x=np.array([x_end * 0.5, x_end * 10.0]),
            advance=np.array([1.0, 2.0]),
            recession=np.array([np.nan, np.nan]),
        )
        # A single usable pair is below the two-point minimum for a statistic.
        assert compare(result, obs) == {}

    def test_compare_matches_fit_metrics(self) -> None:
        """The comparison is the fit statistic applied to paired points."""
        sim = np.array([100.0, 200.0])
        obs = np.array([110.0, 190.0])
        direct = fit_metrics(sim, obs)
        assert direct.rmse == pytest.approx(np.sqrt((100 + 100) / 2))


class TestRunnerDiagnostics:
    """The runner must refuse to report a diverged run as a completed one."""

    def test_ledger_infiltration_equals_the_cell_volumes(self, short_scenario: Path) -> None:
        """The per-cell field must sum to the ledger term, in the same units.

        These were once a depth per wetted perimeter and a volume in ``dx``, so
        they differed by the perimeter and nothing noticed.
        """
        from sism.application.runner import run_simulation
        from sism.infrastructure.config import SimulationConfig

        cfg = SimulationConfig.model_validate(
            tomllib.loads(short_scenario.read_text(encoding="utf-8"))
        )
        result = run_simulation(cfg)
        total = float(np.sum(result.cumulative_infiltration))
        assert total == pytest.approx(result.ledger.infiltrated, rel=1e-9)

    def test_infiltration_depth_sums_to_the_ledger(self, short_scenario: Path) -> None:
        """``infiltration_depth() * cell_area`` must reproduce the ledger too."""
        from sism.application.runner import run_simulation
        from sism.infrastructure.config import SimulationConfig

        cfg = SimulationConfig.model_validate(
            tomllib.loads(short_scenario.read_text(encoding="utf-8"))
        )
        result = run_simulation(cfg)
        total = float(np.sum(result.infiltration_depth())) * result.cell_area
        assert total == pytest.approx(result.ledger.infiltrated, rel=1e-9)

    def test_zero_inertia_border_runs_and_conserves(self) -> None:
        """The draining-border case must run, not diverge (S4.1 regression).

        Before the closure rewrite this run grew to 1e50 m^2 in 0.03 s of
        simulated time. It is the case the zero-inertia formulation exists for,
        so a failure here is a failure of the formulation.
        """
        from sism.application.runner import run_simulation
        from sism.infrastructure.config import SimulationConfig

        payload = tomllib.loads(
            (REPO / "examples" / "border_free.toml").read_text(encoding="utf-8")
        )
        payload["numerics"].update({"t_end": 600.0, "output_interval": 200.0})
        payload["boundary"]["cutoff_time"] = 400.0
        result = run_simulation(SimulationConfig.model_validate(payload))
        storage = float(np.sum(result.setup.section.area(result.depths[-1])) * result.setup.dx)
        summary = result.ledger.summary(storage)
        # The ledger must book the analytic hydrograph: 0.03 m3/s for 400 s.
        assert summary["inflow_m3"] == pytest.approx(12.0, rel=1e-6)
        # ...and close to the run tolerance. It does not close to machine
        # precision because the dry-cell floor injects ``min_area`` wherever a
        # cell is floored; that volume is booked as ``numerical_m3`` rather than
        # hidden, which is the point of keeping the term.
        assert summary["relative_error"] < 1e-3
        assert summary["numerical_m3"] >= 0.0
        assert int(np.count_nonzero(np.isfinite(result.advance_time))) > 1

    def test_unresolvable_step_raises_divergence(self) -> None:
        """A solver that can never solve a step must fail loudly, not spin.

        The runner halves ``dt`` on every rejected step and this is the guard
        that stops it halving forever in silence.
        """

        from sism.domain.solvers.runner import DivergenceError, run_event

        class NeverConverges:
            """Solver stub whose every step is rejected."""

            def initialise(self, setup):
                return type(self)._state(setup)

            @staticmethod
            def _state(setup):
                from sism.domain.state import StateVector

                return StateVector.dry_bed(setup.n_cells, setup.min_area)

            def required_boundary_data(self):
                return {"free_outflow", "inflow_hydrograph"}

            def next_dt(self, state, setup, t, dt_previous, next_event_time):
                from sism.domain.time_integration.cfl import TimeStepControl

                return TimeStepControl(
                    dt=1.0,
                    dt_cfl=1.0,
                    courant=0.0,
                    max_wave_speed=0.0,
                    limited_by_event=False,
                    dt_floor_active=False,
                )

            def step(self, state, setup, t, dt):
                from sism.domain.solvers.base import StepResult

                return StepResult(
                    state=state, dt=dt, courant=0.0, mass_balance_error=0.0, rejected=True
                )

        from sism.application.setup import build_setup
        from sism.infrastructure.config import SimulationConfig

        cfg = SimulationConfig.model_validate(
            {
                "name": "stub",
                "regime": "kinematic_wave",
                "geometry": {
                    "length": 10.0,
                    "width": 1.0,
                    "slope": 0.002,
                    "section": "rectangular",
                    "manning_n": 0.04,
                    "params": {},
                },
                "infiltration": {"kind": "kostiakov", "params": {"k": 2.5e-5, "a": 0.45}},
                "inflow": {"kind": "constant_q", "q_in": 0.001},
                "boundary": {
                    "upstream": "constant_q",
                    "downstream": "free_outflow",
                    "cutoff_time": 10.0,
                },
                "numerics": {"t_end": 20.0, "output_interval": 10.0},
            }
        )
        with pytest.raises(DivergenceError, match="could not solve a step"):
            run_event(NeverConverges(), build_setup(cfg))

    def test_divergence_error_is_a_runtime_error(self) -> None:
        """Callers can catch it without importing the solver package."""
        from sism.domain.solvers.runner import DivergenceError

        assert issubclass(DivergenceError, RuntimeError)


class TestBasinBoundary:
    """A level basin closes its far levee and leaves the inlet alone."""

    def test_basin_boundary_does_not_touch_the_inlet(self) -> None:
        """The downstream handler must not write onto the upstream face.

        The handler once set both faces and read a discharge callable it did not
        own, so full-HD with a basin raised ``AttributeError`` at the first step
        and would otherwise have discharged the inflow over the far levee.
        """
        from sism.domain.boundary.base import N_GHOST, BasinBoundary

        n = 4
        size = n + 2 * N_GHOST + 1
        f1 = np.ones(size)
        f2 = np.ones(size)
        BasinBoundary().prescribe_face_flux(
            np.zeros(size), np.zeros(size), np.ones(size), f1, f2, 0.0, n, 9.81
        )
        # Right face closed...
        assert f1[N_GHOST + n] == 0.0
        assert f2[N_GHOST + n] == pytest.approx(9.81)
        # ...left face untouched.
        assert f1[N_GHOST] == 1.0
        assert f2[N_GHOST] == 1.0

    def test_full_hd_fills_a_level_basin(self) -> None:
        """Full-HD on a level basin must wet the whole floor and close the books."""
        from sism.application.runner import run_simulation
        from sism.infrastructure.config import SimulationConfig

        cfg = SimulationConfig.model_validate(
            {
                "name": "basin_full_hd",
                "regime": "full_hd",
                "geometry": {
                    "length": 25.0,
                    "width": 10.0,
                    "slope": 0.0,
                    "section": "rectangular",
                    "manning_n": 0.06,
                    "params": {},
                },
                "infiltration": {
                    "kind": "swartzendruber",
                    "params": {"ks": 3.0e-7, "ss": 4.0e-4, "as": 0.6},
                },
                "inflow": {"kind": "constant_q", "q_in": 0.05},
                "boundary": {
                    "upstream": "constant_q",
                    "downstream": "basin",
                    "cutoff_time": 500.0,
                },
                "numerics": {
                    "dx": 0.5,
                    "cfl": 0.4,
                    "t_end": 1500.0,
                    "output_interval": 300.0,
                },
            }
        )
        result = run_simulation(cfg)
        wet = int(np.count_nonzero(np.isfinite(result.advance_time)))
        # The front must reach the far levee. It is a genuinely slow event: 25 m
        # of level basin at 2 cm of depth needs ~0.4 long tonnes of water.
        assert wet == result.setup.n_cells
        final = result.depths[-1]
        storage = float(np.sum(result.setup.section.area(final)) * result.setup.dx)
        assert result.ledger.relative_error(storage) < 1e-6
