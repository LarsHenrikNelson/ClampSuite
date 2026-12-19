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


def test_header_lines(tmp_path):
    write_atf(np.zeros((64, 2)), FS, path=tmp_path / "h.atf")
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
    assert table.shape == (n, 4)
    np.testing.assert_allclose(table[:, 0], t, rtol=RTOL, atol=0)
    # columns stay in order; zeros compare exactly
    np.testing.assert_allclose(table[:, 1:], data, rtol=RTOL, atol=1e-12)


def test_one_dimensional_input_is_one_column(tmp_path):
    data = np.linspace(-50, 50, 128)
    write_atf(data, FS, path=tmp_path / "one.atf")
    header, table = read_atf(tmp_path / "one.atf")
    assert header[1] == "0\t2"
    assert table.shape == (128, 2)
    np.testing.assert_allclose(table[:, 1], data, rtol=RTOL, atol=1e-12)


def test_integer_input(tmp_path):
    data = np.arange(-32, 32, dtype=np.int16)
    write_atf(data, FS, path=tmp_path / "int.atf")
    _, table = read_atf(tmp_path / "int.atf")
    np.testing.assert_array_equal(table[:, 1], data)


@pytest.mark.parametrize(
    ("n_samples", "n_rows"), [(1, 64), (63, 64), (64, 64), (65, 128), (100, 128)]
)
def test_pads_to_multiple_of_64_with_zeros(tmp_path, n_samples, n_rows):
    data = np.full((n_samples, 1), 7.0)
    write_atf(data, FS, path=tmp_path / "pad.atf")
    _, table = read_atf(tmp_path / "pad.atf")
    assert table.shape == (n_rows, 2)
    np.testing.assert_array_equal(table[:n_samples, 1:], 7.0)
    np.testing.assert_array_equal(table[n_samples:, 1:], 0.0)
    # the time column continues through the padding at the sample rate
    np.testing.assert_allclose(table[:, 0], np.arange(n_rows) / FS, rtol=RTOL)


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
    assert table.shape == (n, 2)
    np.testing.assert_allclose(np.diff(table[:, 0]), 1 / fs, rtol=1e-4)
    np.testing.assert_allclose(table[:, 1], data, rtol=RTOL, atol=1e-12)


def test_directory_path_uses_filename(tmp_path):
    write_atf(np.zeros(64), FS, filename="chirp", path=tmp_path)
    assert (tmp_path / "chirp.atf").is_file()


def test_directory_path_default_filename(tmp_path):
    write_atf(np.zeros(64), FS, path=str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["output.atf"]


@pytest.mark.parametrize("name", ["stim.atf", "STIM.ATF"])
def test_file_path_ignores_filename(tmp_path, name):
    write_atf(np.zeros(64), FS, filename="ignored", path=tmp_path / name)
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_missing_parent_directories_are_created(tmp_path):
    target = tmp_path / "a" / "b" / "stim.atf"
    write_atf(np.zeros(64), FS, path=target)
    assert target.is_file()
    write_atf(np.zeros(64), FS, filename="x", path=tmp_path / "c" / "d")
    assert (tmp_path / "c" / "d" / "x.atf").is_file()


def test_no_path_writes_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_atf(np.zeros(64), FS)
    write_atf(np.zeros(64), FS, filename="named")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["named.atf", "output.atf"]


def test_overwrites_existing_file(tmp_path):
    target = tmp_path / "o.atf"
    write_atf(np.ones((200, 3)), FS, path=target)
    write_atf(np.full(64, 2.0), FS, path=target)
    header, table = read_atf(target)
    assert header[1] == "0\t2"
    assert table.shape == (64, 2)
    np.testing.assert_array_equal(table[:, 1], 2.0)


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
