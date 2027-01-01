"""Edge-case tests for the field CSV input boundary."""

from __future__ import annotations

from pathlib import Path

import pytest

from sism.infrastructure.inputs import (
    InputError,
    _float,
    _read_key_value,
    _require,
    build_config_from_directory,
    inflow_series,
    read_inflow,
)


def _field(directory: Path, **overrides: str) -> Path:
    values = {
        "geometry.csv": "key,value\nlength_m,50\nwidth_m,0.75\nslope,0.002\n"
        "section,triangular\nmanning_n,0.04\nz,0.5\n",
        "infiltration.csv": "key,value\nkind,kostiakov_lewis\nk,2.5e-5\na,0.45\ni_s,4e-7\n",
        "inflow.csv": "time_s,q_m3s\n0,0.0015\n600,0.0015\n1200,0\n",
        "boundary.csv": "key,value\nupstream,constant_q\ndownstream,blocked\n"
        "cutoff_time_s,1200\nq_in,0.0015\n",
        "control.csv": "key,value\nregime,full_hd\ndx_m,1.0\ncfl,0.4\nt_end_s,1800\n"
        "output_interval_s,300\n",
    }
    values.update(overrides)
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in values.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory


def test_key_value_reader_skips_blank_rows_and_supports_wide_sheets(
    tmp_path: Path,
) -> None:
    """Both documented field-book layouts are preserved without empty values."""
    key_value = _read_key_value(_write(tmp_path / "keys.csv", "\n# comment\nkey,value\na,1\nb,\n"))
    assert key_value == {"a": "1"}
    wide = _read_key_value(_write(tmp_path / "wide.csv", "length_m,width_m,slope\n50,0.75,0.002\n"))
    assert wide == {"length_m": "50", "width_m": "0.75", "slope": "0.002"}
    empty = _read_key_value(_write(tmp_path / "empty.csv", "\n# only a comment\n"))
    assert empty == {}


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("a,b,c\n1,2,3\n4,5,6\n", "one data row"),
        ("a,b,c\n1,2\n", "different lengths"),
        ("key,value\nonly_one_cell\n", "has no value"),
    ],
)
def test_key_value_reader_rejects_malformed_layouts(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(InputError, match=match):
        _read_key_value(_write(tmp_path / "bad.csv", text))


def test_key_value_reader_missing_file_and_required_helpers(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="missing input file"):
        _read_key_value(tmp_path / "missing.csv")
    path = tmp_path / "values.csv"
    with pytest.raises(InputError, match="required key"):
        _require({}, "length_m", path)
    with pytest.raises(InputError, match="required numeric key"):
        _float({}, "length_m", path)
    assert _float({}, "width_m", path, 1.0) == 1.0
    with pytest.raises(InputError, match="not a number"):
        _float({"length_m": "50 m"}, "length_m", path)


def test_inflow_reader_skips_blank_rows_and_reports_bad_rows(tmp_path: Path) -> None:
    path = _write(tmp_path / "inflow.csv", "time_s,q_m3s\n\n0,0.1\n , \n10,0.2\n")
    assert read_inflow(path) == ([0.0, 10.0], [0.1, 0.2])
    assert inflow_series(tmp_path) == ([0.0, 10.0], [0.1, 0.2])
    bad = _write(tmp_path / "bad.csv", "time_s,q_m3s\n0,0.1\n10\n")
    with pytest.raises(InputError, match="not a numeric row"):
        read_inflow(bad)
    missing = tmp_path / "missing.csv"
    with pytest.raises(InputError, match="missing input file"):
        read_inflow(missing)


def test_field_loader_accepts_thesis_parameter_aliases(tmp_path: Path) -> None:
    """The thesis a/b and is spellings map to the Python k/a/i_s contract."""
    field = _field(
        tmp_path / "field",
        **{"infiltration.csv": "key,value\nkind,kostiakov_lewis\n" "a,2.5e-5\nb,0.45\nis,4e-7\n"},
    )
    cfg = build_config_from_directory(field)
    assert cfg.infiltration.params == {"k": 2.5e-5, "a": 0.45, "i_s": 4e-7}


def test_field_loader_attaches_spatial_and_cutback_inputs(tmp_path: Path) -> None:
    """Relative spatial paths and both cutback time spellings survive loading."""
    field = _field(
        tmp_path / "field",
        **{
            "infiltration.csv": "key,value\nkind,kostiakov_lewis\nk,2.5e-5\n"
            "a,0.45\ni_s,4e-7\nspatial_field,spatial.csv\n",
            "boundary.csv": "key,value\nupstream,cutback\ndownstream,blocked\n"
            "cutoff_time_s,1200\nq_in,0.0015\ncutback_time,100\ncutback_factor,0.2\n",
        },
    )
    (field / "spatial.csv").write_text("multiplier\n1\n", encoding="utf-8")
    cfg = build_config_from_directory(field, name="field-case")
    assert cfg.name == "field-case"
    assert cfg.infiltration.spatial_field == str((field / "spatial.csv").resolve())
    assert cfg.inflow.cutback_time == 100.0
    assert cfg.inflow.cutback_factor == 0.2


def test_field_loader_wraps_configuration_validation_errors(tmp_path: Path) -> None:
    field = _field(
        tmp_path / "field",
        **{
            "geometry.csv": "key,value\nlength_m,50\nslope,-0.1\nsection,triangular\n"
            "manning_n,0.04\nz,0.5\n"
        },
    )
    with pytest.raises(InputError, match="invalid configuration"):
        build_config_from_directory(field)
