"""functions/curve_fit tests (C8c).

Covers every curve-fit model with known-parameter synthetic recovery
within tolerance, plus the ``CurveFitBase`` fit-failure/guard paths and
the small helpers around them.

Conventions:

- signals are noiseless except for the ``compute_model_metrics`` test,
  which adds seeded gaussian noise (``numpy.random.default_rng(42)``);
- decay fits use an x grid in milliseconds (fs = 10 kHz, 0.1 ms per
  sample), matching the analysis-tier call sites; ``fit_iv`` uses pA/mV
  like the current-clamp epoch IV fit;
- recovery tolerance is 1e-3 relative for noiseless fits, looser where
  the probe showed parameter coupling (increasing power laws) or
  finite-precision optimizer output.

Known-behavior notes pinned by these tests:

- ``SExpDecay`` bounds cap tau at ``x[-1]``, so a decay slower than the
  fit window clamps tau to the window length;
- ``predict()`` raises ``ValueError`` until a fit has succeeded (it
  used to return NaN arrays silently);
- ``ModelMetrics.condition_number`` is the condition number of the
  covariance matrix (the field used to be misnamed ``fim``);
- ``estimate_decay`` reports its y value in the internally-flipped
  (negative) frame for positive-going events;
- ``fit_iv`` on an empty start/end selection returns an all-NaN
  ``IVCurveOutput`` instead of raising (the scipy-version-dependent
  ``SmallSampleWarning`` is not pinned);
- ``fit`` accepts an explicit initial guess via ``p0``: it overrides the
  model's ``_get_initial_params`` and must lie within the effective
  bounds (an infeasible guess fails to the all-NaN result; before the
  named parameter existed, ``p0`` reached scipy through ``**kwargs`` and
  collided with the internally computed one, raising a TypeError);
- a noiseless exact fit's ``compute_model_metrics`` collapse artifacts
  (zero covariance -> inf condition number, 0/0 NaN correlation matrix
  with a RuntimeWarning) only appear when the optimizer lands
  bit-exactly on the generator parameters; one ULP off, the covariance
  is merely ~1e-36 with a valid correlation matrix and the ~86 condition
  number of the well-conditioned Jacobian. Which world a machine lands
  in is platform-dependent (CPU/BLAS kernels), so the exact-fit test
  pins the stable parts and accepts either collapse form (BUG-31).
"""

import warnings
from typing import NamedTuple

import numpy as np
import pytest

from clampsuite.functions.curve_fit import (
    DExpDecay,
    DExpDecayFit,
    Log,
    PowerLaw,
    SExpDecay,
    SExpDecayFit,
    Sigmoid,
    estimate_decay,
    fit_iv,
    linear,
)
from clampsuite.functions.curve_fit.curve_fit_base import CurveFitBase, ModelMetrics
from clampsuite.functions.curve_fit.psc_fit import _fit_psc, psc_sexp
from clampsuite.functions.curve_fit.utilities import _detect_pos_neg

FS = 10000.0
S_R_C = FS / 1000

# 0 .. 99.9 ms grid shared by several decay fits.
X_MS = np.arange(1000) / S_R_C

# -100 .. 500 grid shaped like a current-clamp f-I curve input.
X_FI = np.linspace(-100.0, 500.0, 61)

# 0.01 .. 29.99 grid for the power law fits.
X_POW = np.arange(1, 3000) / 100.0


def rmse(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(expected)) ** 2)))


# --- SExpDecay ------------------------------------------------------------


def test_sexp_decay_recovers_negative_known_parameters():
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    fit = SExpDecay()
    params = fit.fit(X_MS, y)
    assert fit._fit_success
    assert isinstance(params, SExpDecayFit)
    assert params.amplitude == pytest.approx(-20.0, rel=1e-3)
    assert params.tau == pytest.approx(5.0, rel=1e-3)
    assert params.offset == pytest.approx(0.3, rel=1e-3)
    assert rmse(fit.predict(X_MS), y) < 1e-6


def test_sexp_decay_recovers_positive_known_parameters():
    y = 15.0 * np.exp(-X_MS / 8.0) + 2.0
    fit = SExpDecay()
    params = fit.fit(X_MS, y)
    assert fit._fit_success
    assert params.amplitude == pytest.approx(15.0, rel=1e-3)
    assert params.tau == pytest.approx(8.0, rel=1e-3)
    assert params.offset == pytest.approx(2.0, rel=1e-3)
    assert rmse(fit.predict(X_MS), y) < 1e-6


def test_sexp_decay_tau_clamps_to_the_window_end():
    # The bounds cap tau at x[-1]: a decay slower than the window cannot
    # be resolved and the fit trades amplitude against offset instead.
    y = -20.0 * np.exp(-X_MS / 200.0)
    fit = SExpDecay()
    params = fit.fit(X_MS, y)
    assert fit._fit_success
    assert params.tau == pytest.approx(X_MS[-1], rel=1e-6)


def test_sexp_decay_fit_with_too_few_points_returns_nan():
    fit = SExpDecay()
    params = fit.fit(X_MS[:3], np.array([-20.0, -12.0, -7.0]))
    assert not fit._fit_success
    assert isinstance(params, SExpDecayFit)
    assert np.isnan(params.amplitude)
    assert np.isnan(params.tau)
    assert np.isnan(params.offset)


def test_sexp_decay_fit_nan_data_fails_cleanly():
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    y[5] = np.nan
    fit = SExpDecay()
    params = fit.fit(X_MS, y)
    assert not fit._fit_success
    assert np.isnan(params.tau)


def test_sexp_decay_fit_flat_data_fails_cleanly():
    # Flat data gives amplitude == 0, which produces degenerate bounds
    # (lower == upper) that scipy rejects -> the fit fails to NaN.
    fit = SExpDecay()
    params = fit.fit(np.arange(50) / S_R_C, np.zeros(50))
    assert not fit._fit_success
    assert np.isnan(params.tau)


def test_sexp_decay_predict_before_fit_raises():
    fit = SExpDecay()
    with pytest.raises(ValueError, match="Must call fit"):
        fit.predict(X_MS)


def test_sexp_decay_predict_after_failed_fit_raises():
    fit = SExpDecay()
    fit.fit(np.arange(50) / S_R_C, np.zeros(50))
    assert not fit._fit_success
    with pytest.raises(ValueError, match="Must call fit"):
        fit.predict(X_MS)


def test_sexp_decay_model_metrics_before_fit_raises():
    fit = SExpDecay()
    with pytest.raises(ValueError, match="Must call fit"):
        fit.compute_model_metrics(X_MS, np.ones(X_MS.size))


def test_sexp_decay_model_metrics_on_noisy_fit():
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    rng = np.random.default_rng(42)
    y_noisy = y + rng.normal(0.0, 0.05, X_MS.size)
    fit = SExpDecay()
    fit.fit(X_MS, y_noisy)
    fit.compute_model_metrics(X_MS, y_noisy)
    metrics = fit._model_metrics
    assert metrics.reduced_chisq == pytest.approx(0.002451, rel=0.05)
    assert metrics.r2 == pytest.approx(0.999734, abs=1e-3)
    assert metrics.parameter_uncertainties == pytest.approx([0.07, 0.1, 0.59], rel=0.15)
    assert np.diag(metrics.correlation_matrix) == pytest.approx([1.0, 1.0, 1.0])
    assert metrics.condition_number == pytest.approx(86.207, rel=0.05)


def test_sexp_decay_model_metrics_on_exact_fit():
    # A noiseless fit reproduces the data to float precision, so residuals,
    # r2 and the reduced chi-squared are perfect. Whether the optimizer
    # lands *bit-exactly* on the generator parameters is platform-dependent:
    # the CI runner pool's CPU/BLAS kernels shift the converged parameters
    # by ULP-scale bits (BUG-31: the ubuntu-3.12 leg of the C8d push landed
    # one ULP off while 3.11/3.13/3.14 and Windows collapsed exactly). Only
    # the scale-collapse artifacts of the covariance differ between worlds:
    # bit-exact -> pcov == 0, condition number inf, correlation matrix 0/0
    # (NaN) with a RuntimeWarning from the division; one ULP off -> pcov
    # ~1e-36 but finite, condition number ~86.2 (the scale-invariant
    # conditioning of the Jacobian, cf. the noisy fit above), a valid
    # correlation matrix and no warnings. The stable parts are pinned and
    # each world's collapse artifacts are accepted in their own branch.
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    fit = SExpDecay()
    fit.fit(X_MS, y)
    assert fit._fit_success
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit.compute_model_metrics(X_MS, y)
    # Only the platform-dependent 0/0 correlation-matrix warning may appear.
    assert all(issubclass(warning.category, RuntimeWarning) for warning in caught)
    metrics = fit._model_metrics
    assert metrics.reduced_chisq == pytest.approx(0.0, abs=1e-20)
    assert metrics.r2 == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(metrics.residuals)) == pytest.approx(0.0, abs=1e-12)
    assert np.max(np.abs(metrics.parameter_uncertainties)) < 1e-6
    if np.isinf(metrics.condition_number):
        assert np.isnan(metrics.correlation_matrix).all()
    else:
        assert metrics.condition_number == pytest.approx(86.2, rel=0.05)
        assert np.all(np.isfinite(metrics.correlation_matrix))
        assert np.allclose(np.diag(metrics.correlation_matrix), 1.0)


def test_sexp_decay_accepts_explicit_bounds():
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    fit = SExpDecay()
    params = fit.fit(
        X_MS,
        y,
        bounds=([-np.inf, 0.0, -np.inf], [np.inf, 50.0, np.inf]),
    )
    assert fit._fit_success
    assert params.amplitude == pytest.approx(-20.0, rel=1e-6)
    assert params.tau == pytest.approx(5.0, rel=1e-6)
    assert params.offset == pytest.approx(0.3, rel=1e-6)


def test_sexp_decay_get_bounds_matches_data_orientation():
    y_dec = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    amplitude = y_dec[0] - y_dec[-1]  # < 0
    lb, ub = SExpDecay()._get_bounds(X_MS, y_dec)
    assert lb == pytest.approx([amplitude * 2, 0.0, -np.inf])
    assert ub == pytest.approx([0.0, X_MS[-1], np.inf])

    y_inc = 15.0 * np.exp(-X_MS / 8.0) + 2.0
    amplitude = y_inc[0] - y_inc[-1]  # > 0
    lb, ub = SExpDecay()._get_bounds(X_MS, y_inc)
    assert lb == pytest.approx([0.0, 0.0, -np.inf])
    assert ub == pytest.approx([amplitude * 2, X_MS[-1], np.inf])


def test_sexp_decay_accepts_caller_p0():
    """An explicit initial guess reaches scipy. ``fit`` used to forward
    ``**kwargs`` straight to ``curve_fit`` alongside its own ``p0``, so
    any caller-provided ``p0`` raised ``TypeError: got multiple values
    for keyword argument 'p0'`` (BUG-41)."""
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    default = SExpDecay()
    default.fit(X_MS, y)

    fit = SExpDecay()
    params = fit.fit(X_MS, y, p0=(-20.0, 5.0, 0.3))

    assert fit._fit_success
    assert params.amplitude == pytest.approx(default.params.amplitude)
    assert params.tau == pytest.approx(default.params.tau)
    assert params.offset == pytest.approx(default.params.offset)


def test_fit_caller_p0_overrides_the_model_default():
    """Precedence: the caller's ``p0`` wins over ``_get_initial_params``.
    The model's seed is only consulted when the caller passes none."""

    class SeedSpy(SExpDecay):
        def _get_initial_params(self, x, y):
            self.seed_used = True
            return None

    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3

    default = SeedSpy()
    default.fit(X_MS, y)
    assert default.seed_used

    caller = SeedSpy()
    caller.fit(X_MS, y, p0=(-20.0, 5.0, 0.3))
    assert not hasattr(caller, "seed_used")
    assert caller._fit_success
    assert caller.params.tau == pytest.approx(5.0, rel=1e-3)


def test_fit_infeasible_p0_fails_to_nan():
    """A guess outside the effective bounds is not clipped: scipy rejects
    it and the fit fails to the all-NaN result per the standard failure
    contract."""
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    fit = SExpDecay()
    # The amplitude bounds for this decreasing trace are [2 * -20.3, 0.0];
    # +5.0 lies outside them, so scipy raises before optimizing.
    params = fit.fit(X_MS, y, p0=(5.0, 5.0, 0.3))

    assert not fit._fit_success
    assert np.isnan(params.amplitude)
    assert np.isnan(params.tau)
    assert np.isnan(params.offset)


# --- DExpDecay ------------------------------------------------------------


def test_dexp_decay_recovers_negative_known_parameters():
    x = np.arange(3000) / S_R_C
    y = 2.0 - 40.0 * np.exp(-x / 5.0) - 60.0 * np.exp(-x / 50.0)
    fit = DExpDecay()
    params = fit.fit(x, y)
    assert fit._fit_success
    assert isinstance(params, DExpDecayFit)
    assert params.amplitude_fast == pytest.approx(-40.0, rel=1e-3)
    assert params.amplitude_slow == pytest.approx(-60.0, rel=1e-3)
    assert params.tau_slow == pytest.approx(50.0, rel=1e-3)
    assert params.multiplier == pytest.approx(0.1, rel=1e-3)
    assert params.offset == pytest.approx(2.0, rel=1e-3)
    # tau_fast is derived: tau_slow * multiplier.
    assert params.tau_slow * params.multiplier == pytest.approx(5.0, rel=1e-3)
    assert rmse(fit.predict(x), y) < 1e-6


def test_dexp_decay_recovers_positive_known_parameters():
    x = np.arange(3000) / S_R_C
    y = 40.0 * np.exp(-x / 5.0) + 60.0 * np.exp(-x / 50.0) + 2.0
    fit = DExpDecay()
    params = fit.fit(x, y)
    assert fit._fit_success
    assert params.amplitude_fast == pytest.approx(40.0, rel=1e-3)
    assert params.amplitude_slow == pytest.approx(60.0, rel=1e-3)
    assert params.tau_slow == pytest.approx(50.0, rel=1e-3)
    assert params.multiplier == pytest.approx(0.1, rel=1e-3)
    assert params.offset == pytest.approx(2.0, rel=1e-3)


def test_dexp_decay_fit_with_too_few_points_returns_nan():
    fit = DExpDecay()
    params = fit.fit(np.arange(5, dtype=float), np.arange(5, dtype=float))
    assert not fit._fit_success
    assert np.isnan(params.amplitude_fast)


def test_dexp_decay_get_bounds_matches_data_orientation():
    x = np.arange(3000) / S_R_C
    y_dec = 2.0 - 40.0 * np.exp(-x / 5.0) - 60.0 * np.exp(-x / 50.0)
    amplitude = y_dec[0] - y_dec[-1]  # < 0
    lb, ub = DExpDecay()._get_bounds(x, y_dec)
    assert lb == pytest.approx([amplitude * 2, amplitude * 2, 0.0, 0.0, -np.inf])
    assert ub == pytest.approx([0.0, 0.0, x[-1], 1.0, np.inf])

    y_inc = 40.0 * np.exp(-x / 5.0) + 60.0 * np.exp(-x / 50.0) + 2.0
    amplitude = y_inc[0] - y_inc[-1]  # > 0
    lb, ub = DExpDecay()._get_bounds(x, y_inc)
    assert lb == pytest.approx([0.0, 0.0, 0.0, 0.0, -np.inf])
    assert ub == pytest.approx([amplitude * 2, amplitude * 2, x[-1], 1.0, np.inf])


# --- Log ------------------------------------------------------------------


def test_log_recovers_known_parameters():
    x = np.arange(1, 300) / 10.0
    y = 2.5 * np.log(x) + 4.0
    fit = Log()
    params = fit.fit(x, y)
    assert fit._fit_success
    assert params.vscale == pytest.approx(2.5, rel=1e-3)
    assert params.offset == pytest.approx(4.0, rel=1e-3)
    assert params.xshift == pytest.approx(0.0, abs=1e-6)
    assert rmse(fit.predict(x), y) < 1e-6


def test_log_fits_x_grids_containing_zero():
    # The xshift initial guess sits strictly inside the bounds, so a grid
    # that starts at 0 no longer starts the fit at the log(0) singularity
    # (it used to fail with a divide-by-zero warning).
    x = np.arange(200) / 10.0
    y = 2.5 * np.log(x + 2.0) + 4.0
    fit = Log()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = fit.fit(x, y)
    assert fit._fit_success
    assert params.vscale == pytest.approx(2.5, rel=1e-3)
    assert params.offset == pytest.approx(4.0, rel=1e-3)
    assert params.xshift == pytest.approx(-2.0, abs=1e-6)
    assert rmse(fit.predict(x), y) < 1e-6


def test_log_non_finite_data_fails_cleanly():
    # Garbage in: a -inf y value (log(0) evaluated by the caller) fails
    # the fit without warnings -> NaN parameters.
    x = np.arange(200) / 10.0
    with np.errstate(divide="ignore"):
        y = 2.5 * np.log(x) + 4.0  # y[0] = -inf
    fit = Log()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = fit.fit(x, y)
    assert not fit._fit_success
    assert np.isnan(params.vscale)


def test_log_fit_with_too_few_points_returns_nan():
    fit = Log()
    params = fit.fit(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert not fit._fit_success
    assert np.isnan(params.vscale)


def test_log_initial_params_keep_xshift_inside_bounds():
    x = np.arange(200) / 10.0
    y = 2.5 * np.log(x + 2.0) + 4.0
    fit = Log()
    p0 = fit._get_initial_params(x, y)
    lb, ub = fit._get_bounds(x, y)
    assert len(p0) == 3
    # ub[2] = min(x) - 1e-6; the p0 xshift sits strictly below it.
    assert ub[2] == pytest.approx(np.min(x) - 1e-6)
    assert p0[2] == pytest.approx(np.min(x) - (np.max(x) - np.min(x)) / 10.0)
    assert p0[2] < ub[2]
    assert lb == pytest.approx([-np.inf, -np.inf, -np.inf])
    assert ub[:2] == pytest.approx([np.inf, np.inf])


# --- Sigmoid --------------------------------------------------------------


def test_sigmoid_recovers_known_parameters():
    y = 30.0 / (1.0 + np.exp((X_FI - 200.0) / -50.0))
    fit = Sigmoid()
    params = fit.fit(X_FI, y)
    assert fit._fit_success
    assert params.max_value == pytest.approx(30.0, rel=1e-5)
    assert params.midpoint == pytest.approx(200.0, rel=1e-5)
    assert params.slope == pytest.approx(50.0, rel=1e-5)
    assert params.offset == pytest.approx(0.0, abs=1e-4)
    assert rmse(fit.predict(X_FI), y) < 1e-5


def test_sigmoid_recovers_positive_offset():
    y = 30.0 / (1.0 + np.exp((X_FI - 200.0) / -50.0)) + 2.0
    fit = Sigmoid()
    params = fit.fit(X_FI, y)
    assert fit._fit_success
    assert params.max_value == pytest.approx(30.0, rel=1e-6)
    assert params.midpoint == pytest.approx(200.0, rel=1e-6)
    assert params.slope == pytest.approx(50.0, rel=1e-6)
    assert params.offset == pytest.approx(2.0, rel=1e-6)


def test_sigmoid_fits_decreasing_data_with_negative_max_value():
    # Bounds force slope > 0 (an increasing sigmoid); decreasing data is
    # absorbed by a negative max_value with a compensating offset.
    y = 30.0 - 30.0 / (1.0 + np.exp((X_FI - 200.0) / -50.0))
    fit = Sigmoid()
    params = fit.fit(X_FI, y)
    assert fit._fit_success
    assert params.max_value == pytest.approx(-30.0, rel=1e-3)
    assert params.midpoint == pytest.approx(200.0, rel=1e-3)
    assert params.slope == pytest.approx(50.0, rel=1e-3)
    assert params.offset == pytest.approx(30.0, rel=1e-3)


def test_sigmoid_fit_with_too_few_points_returns_nan():
    fit = Sigmoid()
    params = fit.fit(np.arange(4, dtype=float), np.arange(4, dtype=float))
    assert not fit._fit_success
    assert np.isnan(params.max_value)


def test_sigmoid_initial_params_and_bounds():
    fit = Sigmoid()
    p0 = fit._get_initial_params(X_FI, np.ones(X_FI.size))
    lb, ub = fit._get_bounds(X_FI, np.ones(X_FI.size))
    assert p0 == pytest.approx([1.0, np.mean(X_FI), 30.0, 0.0])
    assert lb == pytest.approx([-np.inf, -np.inf, 1e-6, 0.0])
    assert ub == pytest.approx([np.inf, np.inf, np.inf, np.inf])


# --- PowerLaw -------------------------------------------------------------


def test_power_law_recovers_decreasing_known_parameters():
    y = 20.0 * (X_POW + 0.05) ** -1.2 + 0.5
    fit = PowerLaw()
    params = fit.fit(X_POW, y)
    assert fit._fit_success
    assert params.amplitude == pytest.approx(20.0, rel=1e-3)
    assert params.shift == pytest.approx(0.05, rel=1e-3)
    assert params.alpha == pytest.approx(1.2, rel=1e-3)
    assert params.offset == pytest.approx(0.5, rel=1e-3)
    assert rmse(fit.predict(X_POW), y) < 1e-6


def test_power_law_fits_increasing_data_within_tolerance():
    # Negative-amplitude power laws are only weakly identified: the fit
    # converges to a nearby parameter set (a few percent off) whose curve
    # still matches the data closely.
    y = -20.0 * (X_POW + 0.05) ** -1.2 + 20.0
    fit = PowerLaw()
    params = fit.fit(X_POW, y)
    assert fit._fit_success
    assert params.amplitude == pytest.approx(-19.3619, rel=0.05)
    assert params.shift == pytest.approx(0.0527, abs=0.01)
    assert params.alpha == pytest.approx(1.2295, rel=0.05)
    assert params.offset == pytest.approx(19.6629, rel=0.05)
    assert rmse(fit.predict(X_POW), y) < 0.3


def test_power_law_get_bounds_matches_data_orientation():
    y_dec = 20.0 * (X_POW + 0.05) ** -1.2 + 0.5
    lb, ub = PowerLaw()._get_bounds(X_POW, y_dec)
    assert lb == pytest.approx([0.0, 1e-5, 0.001, 0.0])
    assert ub == pytest.approx([np.inf, np.max(X_POW) / 2.0, 2.0, np.max(y_dec)])

    y_inc = -20.0 * (X_POW + 0.05) ** -1.2 + 20.0
    lb, ub = PowerLaw()._get_bounds(X_POW, y_inc)
    assert lb == pytest.approx([-np.inf, 1e-5, 0.001, 0.0])
    assert ub == pytest.approx([0.0, np.max(X_POW) / 2.0, 2.0, np.max(y_inc)])


def test_power_law_initial_params_match_the_data_trend():
    # The two old branches were byte-identical; the collapsed guess is
    # (y[0] - y[-1], median(dt)/2, 0.3, max(y[-1], 0)) for either trend.
    y_dec = 20.0 * (X_POW + 0.05) ** -1.2 + 0.5
    y_inc = -20.0 * (X_POW + 0.05) ** -1.2 + 20.0
    for y in (y_dec, y_inc):
        p0 = PowerLaw()._get_initial_params(X_POW, y)
        assert p0 == pytest.approx(
            (
                max(y[0] - y[-1], -1e3),
                max(np.median(np.diff(X_POW)) / 2.0, 1e-4),
                0.3,
                max(y[-1], 0.0),
            )
        )


def test_power_law_fit_with_too_few_points_returns_nan():
    fit = PowerLaw()
    params = fit.fit(np.arange(4, dtype=float), np.arange(4, dtype=float))
    assert not fit._fit_success
    assert np.isnan(params.amplitude)


# --- fit_iv / linear ------------------------------------------------------


def test_fit_iv_recovers_known_line():
    current = np.linspace(-400.0, 400.0, 9)
    voltage = 0.05 * current + 10.0
    result = fit_iv(current, voltage)
    # membrane_resistance = slope * 1000 converts mV/pA to Mohm.
    assert result.membrane_resistance == pytest.approx(50.0, rel=1e-9)
    assert result.slope == pytest.approx(0.05, rel=1e-9)
    assert result.intercept == pytest.approx(10.0, abs=1e-9)


def test_fit_iv_window_limits_the_regression():
    # A rectified I-V: the sub-zero branch has a steeper slope. The
    # default fit spans both branches; start=0 restricts the regression
    # to the positive branch only.
    current = np.linspace(-400.0, 400.0, 9)
    voltage = np.where(current < 0, 0.2 * current + 10.0, 0.05 * current + 10.0)
    full = fit_iv(current, voltage)
    assert full.slope == pytest.approx(0.125, rel=1e-6)
    assert full.intercept == pytest.approx(-6.666667, abs=1e-5)
    assert full.membrane_resistance == pytest.approx(125.0, rel=1e-6)

    positive = fit_iv(current, voltage, start=0.0)
    assert positive.slope == pytest.approx(0.05, rel=1e-9)
    assert positive.intercept == pytest.approx(10.0, abs=1e-9)
    assert positive.membrane_resistance == pytest.approx(50.0, rel=1e-9)


def test_fit_iv_rectify_fits_the_absolute_fold():
    current = np.linspace(-400.0, 400.0, 9)
    voltage = 0.05 * current + 10.0
    result = fit_iv(current, voltage, rectify=True)
    assert result.slope == pytest.approx(0.0278571428, rel=1e-6)
    assert result.intercept == pytest.approx(7.1428571428, rel=1e-6)
    assert result.membrane_resistance == pytest.approx(27.8571428, rel=1e-6)


def test_fit_iv_empty_selection_returns_nan_output():
    # An empty selection yields the all-NaN fit instead of raising. fit_iv
    # guards the empty selection itself because scipy's empty-input
    # behavior differs by version (scipy < 1.16 raises ValueError; scipy
    # >= 1.16 emits SmallSampleWarning and returns NaN), so only the NaN
    # contract is pinned here, not the version-dependent warning.
    current = np.linspace(-400.0, 400.0, 9)
    voltage = 0.05 * current + 10.0
    result = fit_iv(current, voltage, start=10000.0, end=20000.0)
    assert np.isnan(result.membrane_resistance)
    assert np.isnan(result.slope)
    assert np.isnan(result.intercept)


def test_linear_model_evaluates_slope_and_intercept():
    assert linear(np.array([1.0, 2.0, 3.0]), 2.0, 1.0) == pytest.approx([3.0, 5.0, 7.0])


# --- psc_sexp / _fit_psc --------------------------------------------------


def test_psc_sexp_default_parameters_shape():
    y = psc_sexp(X_MS)
    # The double-exponential PSC template: zero at onset, peak slightly
    # below the nominal amplitude, then decay towards zero. The default
    # decay tau is 50 ms, so at the end of the 99.9 ms grid the trace is
    # only ~2 decay taus in (~-3.2 pA of the -20 pA amplitude).
    assert y[0] == 0.0
    assert y.min() == pytest.approx(-19.7792, abs=1e-3)
    assert y.argmin() == 67  # peak at 6.7 ms
    assert y[-1] == pytest.approx(-3.2454, abs=1e-3)


def test_psc_sexp_scales_with_amplitude_and_sign():
    x = np.arange(1000) / S_R_C
    inward = psc_sexp(x, amplitude=-25.0, rise_tau=0.3, decay_tau=5.0, risepower=0.5)
    assert inward.min() == pytest.approx(-24.7161, abs=1e-3)
    assert inward.argmin() == 7  # peak at 0.7 ms

    outward = psc_sexp(x, amplitude=25.0, rise_tau=0.3, decay_tau=5.0, risepower=0.5)
    assert outward.max() == pytest.approx(24.7161, abs=1e-3)
    assert outward.argmin() == 0  # positive trace: minimum stays at onset


def test_psc_sexp_risepower_shifts_the_peak():
    x = np.arange(1000) / S_R_C
    fast = psc_sexp(x, amplitude=-25.0, rise_tau=0.3, decay_tau=5.0, risepower=0.5)
    slow = psc_sexp(x, amplitude=-25.0, rise_tau=0.3, decay_tau=5.0, risepower=1.0)
    assert fast.argmin() == 7  # risepower 0.5 peaks at 0.7 ms
    assert slow.argmin() == 9  # risepower 1 peaks later, at 0.9 ms
    assert slow.min() == pytest.approx(-23.7453, abs=1e-3)


def _event_acquisition(amplitude: float) -> np.ndarray:
    array = np.zeros(1000)
    array[:400] = psc_sexp(
        np.arange(400) / S_R_C,
        amplitude=amplitude,
        rise_tau=0.3,
        decay_tau=4.0,
        risepower=0.6,
    )
    return array


def test_fit_psc_recovers_negative_event_with_auto_direction():
    popt = _fit_psc(_event_acquisition(-25.0), 0.0, 40.0, FS, None)
    assert popt == pytest.approx([-25.0, 0.3, 4.0, 0.6], rel=1e-3)


def test_fit_psc_recovers_positive_event_with_auto_direction():
    popt = _fit_psc(_event_acquisition(25.0), 0.0, 40.0, FS, None)
    assert popt == pytest.approx([25.0, 0.3, 4.0, 0.6], rel=1e-3)


def test_fit_psc_explicit_direction_matches_auto_detection():
    array = _event_acquisition(-25.0)
    auto = _fit_psc(array, 0.0, 40.0, FS, None)
    explicit = _fit_psc(array, 0.0, 40.0, FS, "negative")
    assert explicit == pytest.approx(auto)


# --- estimate_decay -------------------------------------------------------


def test_estimate_decay_negative_event_is_exact():
    signal = -20.0 * np.exp(-np.arange(100) / 10.0)
    est_y, est_x = estimate_decay(signal)
    assert est_y == pytest.approx(-20.0 / np.e, rel=1e-9)
    assert est_x == pytest.approx(10.0, abs=1e-9)


def test_estimate_decay_positive_event_reports_flipped_frame():
    # Positive-going events are flipped internally and the y value is NOT
    # mirrored back: callers (PostsynapticEvent.estimate_decay) do that.
    signal = 20.0 * np.exp(-np.arange(100) / 10.0)
    est_y, est_x = estimate_decay(signal)
    assert est_y == pytest.approx(-20.0 / np.e, rel=1e-9)
    assert est_x == pytest.approx(10.0, abs=1e-9)


def test_estimate_decay_without_return_to_baseline_is_nan():
    signal = -20.0 * np.exp(-np.arange(10) / 1000.0)
    est_y, est_x = estimate_decay(signal)
    assert np.isnan(est_y)
    assert np.isnan(est_x)


@pytest.mark.parametrize("rest", [-3.0, 0.0, 3.0])
def test_estimate_decay_zero_amplitude_is_nan(rest):
    # BUG-52: peak and baseline at the same value leave nothing to decay from.
    est_y, est_x = estimate_decay(np.array([0.0, rest, rest / 2, 0.0]))
    assert np.isnan(est_y)
    assert np.isnan(est_x)


def test_estimate_decay_empty_array_raises():
    # Empty arrays raise on the max() reduction; there is no NaN branch
    # for them (the old dead else was removed in C8c).
    with pytest.raises(ValueError):
        estimate_decay(np.array([]))


# --- utilities / CurveFitBase ---------------------------------------------


def test_detect_pos_neg_matrix():
    assert _detect_pos_neg(np.array([1.0, 2.0, 3.0])) == "positive"
    assert _detect_pos_neg(np.array([-3.0, -2.0, -1.0])) == "negative"
    # |max| == |min| counts as negative.
    assert _detect_pos_neg(np.array([0.0, 0.0])) == "negative"
    assert _detect_pos_neg(np.array([-1.0, 5.0])) == "positive"


def test_curve_fit_base_is_abstract():
    with pytest.raises(TypeError):
        CurveFitBase()  # ty: ignore[abstract-class-instantiation]


def test_model_metrics_defaults_are_nan():
    metrics = ModelMetrics()
    assert np.isnan(metrics.reduced_chisq)
    assert np.isnan(metrics.r2)
    assert metrics.residuals.size == 0
    assert metrics.parameter_uncertainties.size == 0
    assert metrics.correlation_matrix.size == 0
    assert np.isnan(metrics.condition_number)


class _LinearFit(NamedTuple):
    slope: float = np.nan
    intercept: float = np.nan


class _LinearModel(CurveFitBase):
    """Minimal concrete model that uses scipy's default p0 and bounds."""

    @staticmethod
    def _fit_function(  # type: ignore[override]
        x: np.ndarray, slope: float, intercept: float
    ) -> np.ndarray:
        return slope * x + intercept

    def _create_nan_result(self) -> _LinearFit:
        return _LinearFit()

    def _create_result(self, popt: tuple) -> _LinearFit:
        return _LinearFit(*popt)


def test_fit_uses_scipy_default_p0_and_unbounded_bounds():
    # A model without _get_initial_params/_get_bounds falls back to
    # scipy's defaults (p0 = ones, unbounded) and still fits.
    x = np.linspace(-10.0, 10.0, 21)
    y = 3.0 * x - 2.0
    fit = _LinearModel()
    params = fit.fit(x, y)
    assert fit._fit_success
    assert params.slope == pytest.approx(3.0, rel=1e-6)
    assert params.intercept == pytest.approx(-2.0, abs=1e-6)


def test_fit_non_converged_optimizer_returns_nan_result():
    # An optimizer that gives up (here forced via max_nfev=1, which makes
    # scipy raise RuntimeError) fails gracefully to the NaN result.
    y = -20.0 * np.exp(-X_MS / 5.0) + 0.3
    fit = SExpDecay()
    params = fit.fit(X_MS, y, max_nfev=1)
    assert not fit._fit_success
    assert np.isnan(params.tau)


def test_fit_iv_empty_input_returns_nan_output():
    # Empty input arrays (e.g. an epoch where every acquisition spiked, so
    # no subthreshold rows reach the I-V fit) take the same all-NaN contract
    # as the empty-selection case instead of crashing on min()/max().
    result = fit_iv(np.array([]), np.array([]))
    assert np.isnan(result.membrane_resistance)
    assert np.isnan(result.slope)
    assert np.isnan(result.intercept)
