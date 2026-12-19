"""functions/kde tests (C8d).

``create_kde`` backs the frozen GUI's mini-analysis distribution plots,
so the KDEpy bandwidth branches and the degenerate-data fallback are
pinned here.  Random draws are seeded; degenerate-data tests ignore
KDEpy's internal divide-by-zero/silverman warnings via marks so the
suite's global warning count stays at the C8b baseline.
"""

import numpy as np
import pandas as pd
import pytest

from clampsuite.functions.kde import create_kde

RNG = np.random.default_rng(42)

AMPLITUDE_DATA = RNG.normal(20.0, 5.0, 500)
RISE_DATA = RNG.exponential(1.5, 500) + 0.2


def make_df(**columns):
    return pd.DataFrame(columns)


def test_isj_kde_grid_and_mode():
    df = make_df(**{"Amp (pA)": AMPLITUDE_DATA})
    density, grid = create_kde(df, "Amp (pA)")
    # Grid length is the next power of two >= n.
    assert grid.size == 2 ** int(np.ceil(np.log2(AMPLITUDE_DATA.size)))
    assert density.size == grid.size
    # Grid spans the data with a 1 % covariance margin on both ends.
    bw = np.cov(AMPLITUDE_DATA)
    assert grid[0] == pytest.approx(AMPLITUDE_DATA.min() - 0.01 * bw)
    assert grid[-1] == pytest.approx(AMPLITUDE_DATA.max() + 0.01 * bw)
    # A normal(20, 5) sample peaks near the true mean with a positive,
    # finite density everywhere (the ISJ bandwidth of this seeded sample
    # puts the mode at ~21.4).
    assert grid[density.argmax()] == pytest.approx(21.44, abs=0.5)
    assert np.all(np.isfinite(density))
    assert np.all(density >= 0.0)


def test_silverman_path_for_the_rise_time_column():
    df = make_df(**{"Rise time (ms)": RISE_DATA})
    density, grid = create_kde(df, "Rise time (ms)")
    assert density.size == grid.size
    # An exponential(1.5) + 0.2 sample is mode-dense right above the
    # 0.2 shift.
    assert grid[density.argmax()] == pytest.approx(0.73, abs=0.15)


def test_nan_rows_are_dropped_before_fitting():
    column = np.concatenate([AMPLITUDE_DATA, np.full(50, np.nan)])
    with_nans, _ = create_kde(make_df(**{"Amp (pA)": column}), "Amp (pA)")
    clean, _ = create_kde(make_df(**{"Amp (pA)": AMPLITUDE_DATA}), "Amp (pA)")
    assert np.array_equal(with_nans, clean)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_constant_data_falls_back_to_a_consistent_grid():
    # ISJ bandwidth selection fails on zero-variance data; the fallback
    # used to return KDEpy's raw (grid, density) tuple as the density,
    # leaving callers with ((grid, density), x).
    df = make_df(**{"Amp (pA)": np.full(50, 3.0)})
    density, grid = create_kde(df, "Amp (pA)")
    assert isinstance(density, np.ndarray)
    assert density.size == grid.size
    assert np.all(np.diff(grid) > 0)
    assert grid[0] <= 3.0 <= grid[-1]
    assert np.all(np.isfinite(density))
    assert np.all(density >= 0.0)
    # The density concentrates at the single data value.
    assert grid[density.argmax()] == pytest.approx(3.0, abs=0.05)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_two_point_data_falls_back_to_a_consistent_grid():
    df = make_df(**{"Amp (pA)": np.array([1.0, 2.0])})
    density, grid = create_kde(df, "Amp (pA)")
    assert density.size == grid.size
    assert grid[0] <= 1.0 and grid[-1] >= 2.0
    assert np.all(np.isfinite(density))
    assert np.all(density >= 0.0)


def test_all_nan_column_raises_a_clear_error():
    df = make_df(**{"Amp (pA)": np.full(50, np.nan)})
    with pytest.raises(ValueError, match="has no data"):
        create_kde(df, "Amp (pA)")
