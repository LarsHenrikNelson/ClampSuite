"""functions/general tests (C8d).

All signals are exact synthetic arrays so every expectation is closed
form.  These helpers are live in the analysis tier (``delta`` and
``baseline_stability`` via ``analysis/current_clamp/acq.py``,
``regress_subset`` via ``functions/mspsc/event.py``); ``charge_transfer``
serves the frozen GUI-era evoked-PSC flow.
"""

import numpy as np
import pytest

from clampsuite.functions.general import (
    baseline_stability,
    charge_transfer,
    delta,
    regress_subset,
)


def test_delta_returns_the_fraction_window_start_and_mean():
    # pulse [100, 300); fraction (0.25, 0.75) -> window [150, 250)
    array = np.concatenate([np.zeros(100), np.full(200, 4.0), np.zeros(100)])
    start, value = delta(array, 100, 300, (0.25, 0.75))
    assert start == 150
    assert value == pytest.approx(4.0)


def test_delta_subtracts_the_pre_pulse_baseline():
    array = np.concatenate([np.full(100, 1.0), np.full(100, 5.0)])
    start, value = delta(array, 100, 200, (0.5, 1.0))
    assert start == 150
    assert value == pytest.approx(4.0)


def test_delta_uses_an_explicit_baseline_mean_when_given():
    array = np.concatenate([np.full(100, 1.0), np.full(100, 5.0)])
    _, value = delta(array, 100, 200, (0.5, 1.0), baseline_mean=2.0)
    assert value == pytest.approx(3.0)


def test_baseline_stability_is_the_absolute_pre_post_difference():
    array = np.concatenate([np.full(100, -1.5), np.zeros(100), np.full(100, 0.5)])
    assert baseline_stability(array, 100, 200) == pytest.approx(2.0)


def test_baseline_stability_is_nan_when_the_pulse_ends_the_array():
    # No post-pulse data to compare against -> NaN sentinel.
    array = np.concatenate([np.zeros(100), np.ones(100)])
    assert np.isnan(baseline_stability(array, 100, 200))


def test_charge_transfer_integrates_a_known_signal():
    # Both quadratures are exact on a constant.
    x = np.linspace(0.0, 10.0, 101)
    assert charge_transfer(x, np.full(101, 2.0), "simpson") == pytest.approx(20.0)
    assert charge_transfer(x, np.full(101, 2.0), "trapezoid") == pytest.approx(20.0)
    # On x**2 Simpson is exact while the trapezoid rule carries its
    # O(h**2) error, so the two methods are genuinely distinct paths.
    y = x**2
    assert charge_transfer(x, y, "simpson") == pytest.approx(1000.0 / 3, abs=1e-6)
    # The trapezoid rule overestimates a convex integrand by
    # (b - a) * h**2 * f'' / 12 = 1/60 here.
    assert charge_transfer(x, y, "trapezoid") == pytest.approx(1000.0 / 3, abs=0.02)
    assert charge_transfer(x, y, "trapezoid") != pytest.approx(1000.0 / 3, abs=1e-6)


def test_charge_transfer_rejects_unknown_methods():
    x = np.arange(10.0)
    with pytest.raises(ValueError, match="Method not recognized"):
        charge_transfer(x, np.ones(10), "midpoint")  # ty: ignore[invalid-argument-type]


def test_regress_subset_returns_the_middle_fraction_slope():
    line = 3.0 * np.arange(100.0) + 1.0
    assert regress_subset(line) == pytest.approx(3.0)
    # Default window is the [10 %, 90 %) slice; check the bounds choice
    # by making the slope outside it different.
    full = np.concatenate([np.full(10, 0.0), 3.0 * np.arange(80.0), np.full(10, 0.0)])
    assert regress_subset(full) == pytest.approx(3.0)


def test_regress_subset_scales_x_by_fs_when_given():
    line = 3.0 * np.arange(100.0) + 1.0
    # x becomes seconds -> the slope is per second instead of per sample.
    assert regress_subset(line, fs=10000.0) == pytest.approx(3.0 * 10000.0)


def test_regress_subset_honors_custom_fractions():
    # [0, 1) window over an exact line -> slope 1 regardless of fraction,
    # so use a kinked array to prove the fraction is applied.
    kinked = np.concatenate([np.zeros(50), 2.0 * np.arange(50.0)])
    assert regress_subset(kinked, start=0.0, stop=0.5) == pytest.approx(0.0)
    assert regress_subset(kinked, start=0.5, stop=1.0) == pytest.approx(2.0)
