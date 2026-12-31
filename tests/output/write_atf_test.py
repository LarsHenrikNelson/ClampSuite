"""``output/write_to_atf.py`` round trips via ``tmp_path`` (C8j).

Files are read back the way ``ChirpAcquisition._load_chirp`` reads them:
``np.loadtxt(..., delimiter="\\t", skiprows=3)``.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from clampsuite.output import write_atf

FS = 10_000.0
# Relative error allowed by the writer's number format (10 significant digits).
RTOL = 1e-9


def read_atf(path: Path) -> tuple[list[str], np.ndarray]:
    """Returns the three header lines and the numeric table (time first)."""
    with open(path) as f:
        header = [f.readline().rstrip("\n") for _ in range(3)]
    table = np.loadtxt(path, delimiter="\t", skiprows=3, ndmin=2)
    return header, table


def padding(n_samples: int) -> tuple[int, int]:
    """Start of the data and length of the file without ``sweep_samples``."""
    hold = -(-n_samples // 62)
    return hold, 64 * hold


def test_header_lines(tmp_path):
    write_atf(np.zeros((62, 2)), FS, path=tmp_path / "h.atf")
    header, table = read_atf(tmp_path / "h.atf")
    assert header[0] == "ATF\t1.0"
    # 0 optional header records, then the column count (time + 2 signals);
    # it was one too many before C8j
    assert header[1] == "0\t3"
    assert header[2] == '""\t""\t""'
    assert table.shape == (64, 3)


def test_round_trip_multi_channel(tmp_path):
    n = 640
    t = np.arange(n) / FS
    data = np.column_stack([100 * np.sin(2 * np.pi * 5 * t), -3.5 * t, np.ones(n)])
    write_atf(data, FS, path=tmp_path / "m.atf")
    _, table = read_atf(tmp_path / "m.atf")
    start, rows = padding(n)
    assert table.shape == (rows, 4)
    np.testing.assert_allclose(table[:, 0], np.arange(rows) / FS, rtol=RTOL, atol=0)
    # columns stay in order; zeros compare exactly
    np.testing.assert_allclose(
        table[start : start + n, 1:], data, rtol=RTOL, atol=1e-12
    )


def test_one_dimensional_input_is_one_column(tmp_path):
    data = np.linspace(-50, 50, 128)
    write_atf(data, FS, path=tmp_path / "one.atf")
    header, table = read_atf(tmp_path / "one.atf")
    assert header[1] == "0\t2"
    assert table.shape == (192, 2)
    np.testing.assert_allclose(table[3:131, 1], data, rtol=RTOL, atol=1e-12)


def test_integer_input(tmp_path):
    data = np.arange(-32, 32, dtype=np.int16)
    write_atf(data, FS, path=tmp_path / "int.atf")
    _, table = read_atf(tmp_path / "int.atf")
    np.testing.assert_array_equal(table[2:66, 1], data)


@pytest.mark.parametrize(
    ("n_samples", "sweep", "start", "n_rows"),
    [
        (1, None, 1, 64),
        (62, None, 1, 64),
        (63, None, 2, 128),
        (190_000, None, 3065, 196_160),
        (190_000, 220_000, 3438, 220_000),
        (48_000, 50_000, 782, 50_000),  # not a multiple of 64
    ],
)
def test_pads_both_ends_with_zeros(tmp_path, n_samples, sweep, start, n_rows):
    data = np.full((n_samples, 1), 7.0)
    write_atf(data, FS, path=tmp_path / "pad.atf", sweep_samples=sweep)
    _, table = read_atf(tmp_path / "pad.atf")
    assert table.shape == (n_rows, 2)
    end = start + n_samples
    # Clampex holds the first and last 1/64 of the sweep: no data there
    assert start >= n_rows / 64 and end <= n_rows - n_rows / 64
    np.testing.assert_array_equal(table[:start, 1], 0.0)
    np.testing.assert_array_equal(table[start:end, 1], 7.0)
    np.testing.assert_array_equal(table[end:, 1], 0.0)
    # the time column continues through the padding at the sample rate
    np.testing.assert_allclose(table[:, 0], np.arange(n_rows) / FS, rtol=RTOL)


def test_sweep_that_is_too_short_raises(tmp_path):
    with pytest.raises(ValueError, match="do not fit into a sweep of 64000"):
        write_atf(np.ones(62_001), FS, tmp_path / "s.atf", sweep_samples=64_000)
    assert not list(tmp_path.iterdir())
    write_atf(np.ones(62_000), FS, tmp_path / "s.atf", sweep_samples=64_000)


@pytest.mark.parametrize("fs", [1_000, 10_000.0, 20_000, 44_100.0])
def test_time_column_follows_sample_rate(tmp_path, fs):
    write_atf(np.zeros(256), fs, path=tmp_path / "t.atf")
    _, table = read_atf(tmp_path / "t.atf")
    assert table[0, 0] == 0.0
    np.testing.assert_allclose(np.diff(table[:, 0]), 1 / fs, rtol=1e-6)


@pytest.mark.parametrize(("fs", "seconds"), [(20_000, 20), (10_000, 120)])
def test_long_recording_time_stamps_stay_distinct(tmp_path, fs, seconds):
    # 6 significant digits repeated time stamps past 10 s at 20 kHz (100 000
    # duplicates in 20 s) and past 100 s at 10 kHz
    n = fs * seconds
    data = 100 * np.sin(2 * np.pi * np.arange(n) / fs)
    write_atf(data, fs, path=tmp_path / "long.atf")
    _, table = read_atf(tmp_path / "long.atf")
    start, rows = padding(n)
    assert table.shape == (rows, 2)
    np.testing.assert_allclose(np.diff(table[:, 0]), 1 / fs, rtol=1e-4)
    np.testing.assert_allclose(table[start : start + n, 1], data, rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("name", ["stim.atf", "STIM.ATF"])
def test_atf_path_is_used_as_given(tmp_path, name):
    written = write_atf(np.zeros(64), FS, tmp_path / name)
    assert written == tmp_path / name
    assert [p.name for p in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize(
    ("name", "expected"),
    [("stim", "stim.atf"), ("stim.txt", "stim.txt.atf"), ("v1.2", "v1.2.atf")],
)
def test_atf_suffix_is_appended(tmp_path, name, expected):
    written = write_atf(np.zeros(64), FS, str(tmp_path / name))
    assert written == tmp_path / expected
    assert [p.name for p in tmp_path.iterdir()] == [expected]


def test_missing_parent_directories_are_created(tmp_path):
    target = tmp_path / "a" / "b" / "stim.atf"
    write_atf(np.zeros(64), FS, target)
    assert target.is_file()


def test_path_is_required():
    with pytest.raises(TypeError):
        write_atf(np.zeros(64), FS)  # ty: ignore[missing-argument]


def test_overwrites_existing_file(tmp_path):
    target = tmp_path / "o.atf"
    write_atf(np.ones((200, 3)), FS, path=target)
    write_atf(np.full(62, 2.0), FS, path=target)
    header, table = read_atf(target)
    assert header[1] == "0\t2"
    assert table.shape == (64, 2)
    np.testing.assert_array_equal(table[1:63, 1], 2.0)


def test_transposed_input_warns(tmp_path):
    data = np.zeros((2, 640))  # signals x samples: wrong orientation
    with pytest.warns(UserWarning, match="may be transposed"):
        write_atf(data, FS, path=tmp_path / "w.atf")
    # written as given: one column per "signal" row
    _, table = read_atf(tmp_path / "w.atf")
    assert table.shape == (64, 641)


@pytest.mark.parametrize("shape", [(64,), (64, 2), (64, 64)])
def test_samples_by_signals_does_not_warn(tmp_path, shape):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_atf(np.zeros(shape), FS, path=tmp_path / "ok.atf")
