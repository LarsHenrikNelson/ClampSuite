"""functions/mspsc tests (C8b).

Covers the mini-PSC event pipeline against deterministic synthetic
signals: ``deconvolve_array`` (fft + weiner), ``find_events``,
``template_match``, the noise/rms helpers, ``PostsynapticEvent``
(peak/baseline/decay/amplitude/rate features and curve-fit decays),
``check_event`` screening (the deduplicating event-creation loop itself lives in the analysis tier and is covered there).

Signal conventions (fs = 10 kHz, 0.1 ms per sample):

- events are negative-going (inward currents) unless stated otherwise;
- ``create_template(..., spacer=0)`` kernels are injected at an onset
  index so the event peak lands at ``onset + 7`` samples (the
  continuous peak sits at t* ~ 0.67 ms and the rising branch is
  steeper than the decay);
- deconvolution detects each event at ``onset - spacer`` (the kernel's
  leading zero spacer delays the response) and also produces two
  ~20 % side-lobe peaks around it; the analysis tier's
  deduplication collapses those to one event per true event.

Known-behavior notes pinned by these tests:

- ``find_events`` thresholds on the trimmed rms of its input, so it
  only sees positive-going (deconvolved) peaks;
- ``est_tau`` is the decay tau measured from the peak (restored
  old-package ``final_tau_x`` semantics), so ``check_event``'s
  ``decay_rise`` and ``min_decay_time`` comparisons work again;
- ``PostsynapticEvent`` with no detectable peak keeps ``peak_index ==
  -1``; callers must check it before reading amplitudes.
"""

import numpy as np
import pytest

from clampsuite.functions.curve_fit import DExpDecay, SExpDecay
from clampsuite.functions.mspsc import (
    PostsynapticEvent,
    deconvolve_array,
    find_events,
    template_match,
)
from clampsuite.functions.mspsc.create_events import EventCriteria, check_event
from clampsuite.functions.mspsc.event_baseline import (
    find_alt_baseline,
    find_baseline,
    find_baseline_climb,
    find_event_baseline,
)
from clampsuite.functions.mspsc.event_finding import _rms, noise_mad
from clampsuite.functions.mspsc.event_peak import _peak_corr, find_peak
from clampsuite.functions.template_psc import TemplateParams, create_template
from clampsuite.preprocess.filter import FIRFilter

FS = 10000.0
S_R_C = FS / 1000

# Deconvolution template and post-deconvolution filter, matching the
# defaults the analysis tier (analysis/postsynaptic/acq.py) uses.
TEMPLATE_PARAMS = TemplateParams(
    amplitude=-15,
    rise_tau=0.3,
    decay_tau=5,
    risepower=0.5,
    length=30,
    spacer=1.5,
    sample_rate=FS,
)
DECON_FILTER = FIRFilter(
    order=351,
    high_pass=None,
    high_width=0,
    low_pass=300,
    low_width=100,
    window="hann",
)
# Milder filter used to pre-filter synthetic acquisitions before the
# deconvolution (the pipeline expects a filtered input).
PRE_FILTER = FIRFilter(
    order=351,
    high_pass=None,
    high_width=0,
    low_pass=2000,
    low_width=400,
    window="hann",
)

CRITERIA = EventCriteria(
    mini_spacing=5,
    amp_threshold=4,
    min_rise_time=0.2,
    max_rise_time=4,
    min_decay_time=0.5,
    decay_rise=True,
)


def add_event(
    array: np.ndarray,
    onset: int,
    amplitude: float,
    rise_tau: float = 0.3,
    decay_tau: float = 5.0,
    length: float = 30.0,
) -> np.ndarray:
    """Add one PSC-shaped event with its onset at ``onset``."""
    template = create_template(
        amplitude=amplitude,
        rise_tau=rise_tau,
        decay_tau=decay_tau,
        risepower=0.5,
        length=length,
        spacer=0.0,
        sample_rate=FS,
    )
    array[onset : onset + template.size] += template
    return array


def clean_event_array() -> np.ndarray:
    """A single -20 pA event with its onset at sample 200 (no noise)."""
    array = np.zeros(600)
    return add_event(array, onset=200, amplitude=-20.0, length=40.0)


def make_event(start_index: int = 185, invert: bool = False) -> PostsynapticEvent:
    """Analyzed event on ``clean_event_array`` (window starts 15 samples
    before the onset, matching the deconvolution alignment)."""
    event = PostsynapticEvent(
        array=clean_event_array(),
        fs=FS,
        start_index=start_index,
        event_length=30.0,
        invert=invert,
    )
    event.analyze()
    return event


ONSETS = np.array([2000, 5000, 8000, 12000, 16000])
AMPS = np.array([-15.0, -8.0, -12.0, -18.0, -10.0])


def filtered_train() -> np.ndarray:
    """A 2 s deterministic train of five events on filtered noise.

    Event amplitudes/tau match the deconvolution template so the
    detection behaves like the real pipeline. ``find_events`` on the
    deconvolution of this train finds 13 peaks: the 5 true events (at
    onset - spacer), 6 side-lobes around the 3 strongest events, and 2
    edge artifacts.
    """
    trace = white_noise_psd(20000, seed=42) * 2.0
    for onset, amp in zip(ONSETS, AMPS):
        add_event(trace, int(onset), float(amp))
    return PRE_FILTER(trace, FS)


def noiseless_event_array(onset: int = 2000) -> np.ndarray:
    """A 4000-sample array with one template-matched event, no noise."""
    array = np.zeros(4000)
    return add_event(array, onset, -15.0)


def spike_train_signal(seed: int = 5) -> np.ndarray:
    """Deconvolution-like signal: sharp positive spikes on a 0.2 pA rms
    noise floor, plus one 0.3 pA spike at 12000 that sits below the
    default sensitivity threshold."""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(20000) * 0.2
    for onset, amp in [(3000, 10.0), (9000, 10.0), (15000, 10.0), (12000, 0.3)]:
        signal[onset : onset + 50] += amp * np.exp(-np.arange(0, 50) / 5.0)
    return signal


def white_noise_psd(n: int, seed: int = 42) -> np.ndarray:
    """Unit-rms frequency-shaped noise (the historical mini-test model)."""
    x_white = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    s = np.fft.rfftfreq(n)
    s = s / np.sqrt(np.mean(s**2))
    return np.fft.irfft(x_white * s, n)


# ---------------------------------------------------------------------------
# noise / rms helpers
# ---------------------------------------------------------------------------


def test_noise_mad_recovers_gaussian_noise_scale():
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(50000)

    assert noise_mad(noise) == pytest.approx(1.0, rel=0.02)


def test_rms_returns_trimmed_mean_and_rms():
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(50000)

    mu, rms = _rms(noise)
    assert mu == pytest.approx(0.0, abs=0.02)
    # Trimming to the middle 95 % of a normal reduces the rms to
    # ~0.87 sigma (conditional E[X^2] = 0.759 within +/- 1.96 sigma).
    assert rms == pytest.approx(0.8736, rel=0.01)


def test_rms_ignores_the_outer_five_percent():
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(20000)
    with_outliers = np.concatenate([noise, np.full(100, 50.0)])

    # A plain rms would be inflated to ~3.5 by the 50 pA outliers; the
    # 2.5 % trimming removes them.
    assert _rms(with_outliers)[1] == pytest.approx(_rms(noise)[1], rel=0.1)


# ---------------------------------------------------------------------------
# find_events
# ---------------------------------------------------------------------------


def test_find_events_finds_spikes_above_sensitivity():
    found = find_events(spike_train_signal(), mini_spacing=5, sensitivity=4, fs=FS)

    for expected in (3000, 9000, 15000):
        assert np.min(np.abs(found - expected)) <= 2


def test_find_events_misses_spikes_below_sensitivity():
    found = find_events(spike_train_signal(), mini_spacing=5, sensitivity=4, fs=FS)

    # The 0.3 pA spike sits under the 4 x rms height threshold.
    assert np.min(np.abs(found - 12000)) > 5


def test_find_events_respects_mini_spacing():
    signal = spike_train_signal(seed=6)
    signal[5000:5050] += 10.0 * np.exp(-np.arange(0, 50) / 5.0)
    signal[5030:5080] += 9.0 * np.exp(-np.arange(0, 50) / 5.0)

    found = find_events(signal, mini_spacing=5, sensitivity=4, fs=FS)
    in_band = [int(peak) for peak in found if 4500 < peak < 5600]

    # The spikes are 30 samples (3 ms) apart, under the 5 ms spacing:
    # only the taller first spike survives.
    assert in_band == [5000]


# ---------------------------------------------------------------------------
# deconvolve_array
# ---------------------------------------------------------------------------


def test_deconvolve_fft_output_shape_and_centering():
    train = filtered_train()
    out = deconvolve_array(train, FS, TEMPLATE_PARAMS, "fft", DECON_FILTER)

    assert out.shape == train.shape
    assert np.all(np.isfinite(out))
    # The function subtracts its own mean before filtering.
    assert abs(out.mean()) < 1e-5


def test_deconvolve_weiner_is_close_to_fft():
    train = filtered_train()
    out_fft = deconvolve_array(train, FS, TEMPLATE_PARAMS, "fft", DECON_FILTER)
    out_weiner = deconvolve_array(train, FS, TEMPLATE_PARAMS, "weiner", DECON_FILTER)

    assert np.allclose(out_fft, out_weiner, atol=1e-3)


def test_deconvolve_detects_events_at_onset_minus_spacer():
    # Noiseless, template-matched event: the deconvolution resolves it
    # to a main peak at onset - spacer plus two ~20 % side-lobes.
    out = deconvolve_array(
        noiseless_event_array(), FS, TEMPLATE_PARAMS, "fft", DECON_FILTER
    )
    peaks = find_events(out, mini_spacing=5, sensitivity=4, fs=FS)

    assert np.array_equal(peaks, np.array([1917, 1985, 2053]))


def test_deconvolve_finds_every_event_in_a_train():
    out = deconvolve_array(filtered_train(), FS, TEMPLATE_PARAMS, "fft", DECON_FILTER)
    peaks = find_events(out, mini_spacing=5, sensitivity=4, fs=FS)

    for onset in ONSETS:
        assert np.min(np.abs(peaks - (onset - 15))) <= 2


def test_deconvolve_weiner_matches_standard_regularization():
    # Regression pin for the wiener branch: the regularization is the
    # noise-to-signal power ratio (the squared ratio left over from the
    # fixed-lambd era under-regularized by the squared SNR).
    train = filtered_train()
    template = create_template(
        amplitude=TEMPLATE_PARAMS.amplitude,
        rise_tau=TEMPLATE_PARAMS.rise_tau,
        decay_tau=TEMPLATE_PARAMS.decay_tau,
        risepower=TEMPLATE_PARAMS.risepower,
        length=TEMPLATE_PARAMS.length,
        spacer=TEMPLATE_PARAMS.spacer,
        sample_rate=TEMPLATE_PARAMS.sample_rate,
    )
    kernel = np.hstack((template, np.zeros(train.size - template.size)))
    H = np.fft.fft(kernel)
    lambda_reg = noise_mad(train) ** 2 / (np.var(train) + 1e-10)
    expected = np.real(
        np.fft.ifft(np.fft.fft(train) * np.conj(H) / (H * np.conj(H) + lambda_reg))
    )
    out = deconvolve_array(train, FS, TEMPLATE_PARAMS, "weiner", DECON_FILTER)

    assert np.allclose(out, DECON_FILTER(expected - expected.mean(), FS))


def test_deconvolve_rejects_signal_shorter_than_template():
    with pytest.raises(ValueError, match="shorter than the template"):
        deconvolve_array(np.zeros(10), FS, TEMPLATE_PARAMS, "fft", DECON_FILTER)


def test_deconvolve_rejects_unknown_decon_type():
    with pytest.raises(ValueError, match="not recognized"):
        deconvolve_array(
            filtered_train(),
            FS,
            TEMPLATE_PARAMS,
            # The invalid decon_type is the point of the test.
            "bad",  # ty: ignore[invalid-argument-type]
            DECON_FILTER,
        )


# ---------------------------------------------------------------------------
# template_match
# ---------------------------------------------------------------------------


def test_template_match_shape_and_peak_location():
    train = filtered_train()
    corr = template_match(train, TEMPLATE_PARAMS)

    assert corr.shape == train.shape
    # Output index i lays the kernel over train[i:]; the kernel's shape
    # starts after its 15-sample spacer, so the correlation peaks at
    # onset - spacer — the same alignment as deconvolve_array (C8g; the
    # old mode="same" centring put it 142 samples after the onset).
    assert int(np.argmax(corr)) == 12000 - 15


# ---------------------------------------------------------------------------
# event_peak
# ---------------------------------------------------------------------------


def test_find_peak_finds_the_event_minimum():
    # PostsynapticEvent passes the raw (negative-going) window.
    window = clean_event_array()[185:485]

    assert find_peak(window, FS, adjust_pos=10) == 22  # onset + 7


def test_find_peak_returns_minus_one_without_an_event():
    window = np.zeros(300)

    assert find_peak(window, FS, adjust_pos=10) == -1


@pytest.mark.parametrize("offset", [-300.0, -100.0, -5.0, 5.0, 40.0, 100.0])
def test_find_peak_ignores_a_constant_offset(offset):
    # BUG-54: heights were measured from zero, so the holding current moved
    # the peak and a positive one flipped the window.
    window = clean_event_array()[185:485]
    window = window + 1.5 * white_noise_psd(window.size, seed=7)

    expected = find_peak(window, FS, adjust_pos=10)

    assert abs(expected - 22) <= 5
    assert find_peak(window + offset, FS, adjust_pos=10) == expected


def test_peak_corr_keeps_the_reported_peak_without_a_deeper_minimum():
    window = np.zeros(200)
    window[35] = -15.0  # shallow dip, 85 % threshold not reached
    window[70:76] = -20.0  # the reported peak

    assert _peak_corr(window, 70, S_R_C) == 70
    # 15 of 20 pA stays below 85 % at any holding current (BUG-54).
    assert _peak_corr(window - 100, 70, S_R_C) == 70


def test_peak_corr_moves_to_an_earlier_deeper_minimum():
    window = np.zeros(200)
    window[35] = -18.0  # deeper than 0.85 x the reported peak
    window[70:76] = -20.0

    assert _peak_corr(window, 70, S_R_C) == 35


# ---------------------------------------------------------------------------
# event_baseline
# ---------------------------------------------------------------------------


def test_find_baseline_lands_before_the_event():
    window = clean_event_array()[185:485]

    assert find_baseline(window, 22, FS) == 4


def test_find_baseline_flips_positive_going_events():
    window = -clean_event_array()[185:485]

    assert find_baseline(window, 22, FS) == 4


@pytest.mark.parametrize("offset", [0.0, -100.0, 40.0])
def test_find_baseline_climb_lands_on_the_onset_at_any_holding_current(offset):
    # The onset sits at window index 15; heights are peak-relative, so the
    # holding current does not move the result.
    window = clean_event_array()[185:485] + offset

    assert find_baseline_climb(window, 22, FS) == 15


def test_find_baseline_climb_on_a_previous_events_tail():
    array = np.zeros(900)
    add_event(array, onset=200, amplitude=-25.0, length=60.0)
    add_event(array, onset=300, amplitude=-20.0, length=40.0)
    window = array[285:585]
    peak = int(np.argmin(window[:60]))

    # The tail is still decaying (sloping up) into the second event, so the
    # climb tops out at the second event's onset, window index 15.
    assert find_baseline_climb(window, peak, FS) == 15


def test_find_baseline_climb_ignores_a_dip_before_the_event():
    window = clean_event_array()[175:475].copy()
    window[5:10] = -6.0

    assert find_baseline_climb(window, 32, FS) == 25


def test_find_baseline_climb_window_starting_inside_the_rise():
    # Every pre-peak sample is already past 35% of the amplitude.
    window = np.array([-10.0, -14.0, -18.0, -20.0, -15.0])

    assert find_baseline_climb(window, 3, FS) == 0
    assert find_baseline_climb(window, 0, FS) == 0


def test_find_event_baseline_dispatches_by_method():
    window = clean_event_array()[185:485]

    assert find_event_baseline(window, 22, FS) == 15  # climb
    assert find_event_baseline(window, 22, FS, "slope_walk") == 4
    assert find_event_baseline(window, 22, FS, "climb") == 15
    with pytest.raises(ValueError, match="Unknown baseline method"):
        find_event_baseline(window, 22, FS, "nope")  # type: ignore


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize(("method", "expected"), [("slope_walk", 189), ("climb", 200)])
def test_postsynaptic_event_baseline_method(invert, method, expected):
    sign = -1 if invert else 1
    event = PostsynapticEvent(
        array=sign * clean_event_array(),
        fs=FS,
        start_index=185,
        event_length=30.0,
        invert=invert,
        baseline_method=method,
    )
    event.analyze()
    assert event["baseline_index"] == expected


def test_find_alt_baseline_picks_the_last_positive_bump():
    window = np.zeros(100)
    window[20] = 0.5
    window[40] = 1.0

    assert find_alt_baseline(window, 90, FS) == 40


def test_find_alt_baseline_without_positive_bumps_returns_zero():
    window = np.full(100, -5.0)

    # Every sample is masked to zero, so the argmax fallback returns 0.
    assert find_alt_baseline(window, 90, FS) == 0


# ---------------------------------------------------------------------------
# PostsynapticEvent
# ---------------------------------------------------------------------------


def test_event_init_state():
    event = PostsynapticEvent(
        array=clean_event_array(), fs=FS, start_index=185, event_length=30.0
    )

    assert event["start_index"] == 185
    assert event["end_index"] == 185 + int(30.0 * S_R_C)
    assert event["peak_index"] == -1
    assert event["baseline_index"] == -1
    assert event["est_tau_index"] == -1
    assert np.isnan(event["est_tau_y"])
    assert event.get_variable("peak_index") == -1


def test_event_setitem_rejects_unknown_keys():
    event = make_event()

    event["peak_index"] = 5
    assert event["peak_index"] == 5
    with pytest.raises(ValueError, match="Index not in PostsynapticEvent"):
        event["unknown"] = 1


def test_analyze_full_lifecycle_inward_event():
    event = make_event()

    assert event["peak_index"] == 207  # onset + 7
    assert event["baseline_index"] == 200  # the onset
    assert event.amplitude() == pytest.approx(19.7729, abs=1e-3)
    assert event.rise_time() == pytest.approx(0.7, abs=1e-6)
    assert event.rise_time(output_type="samples") == 7
    # est_tau is the decay tau from the peak (old final_tau_x):
    # ~5 ms for a 5 ms decay; the rise is excluded.
    assert event.est_tau() == pytest.approx(5.255, abs=5e-3)
    assert event.est_tau(output_type="samples") == pytest.approx(52.55, abs=0.1)
    assert event.rise_rate() == pytest.approx(28.247, abs=1e-2)
    assert event["est_tau_y"] == pytest.approx(-7.274, abs=1e-2)


def test_rise_rate_regress_is_positive_in_both_output_types():
    event = make_event()
    per_ms = event.rise_rate_regress()
    per_sample = event.rise_rate_regress(output_type="samples")

    # The abs used to be applied to the samples branch only, so the
    # default ms output was signed for inward events.
    assert per_ms == pytest.approx(33.946, abs=1e-2)
    assert per_sample == pytest.approx(3.3946, abs=1e-3)
    assert per_ms == pytest.approx(per_sample * (FS / 1000), rel=1e-6)


def test_peak_and_baseline_accessors():
    event = make_event()

    assert event.peak() == (20.7, clean_event_array()[207])
    assert event.baseline() == (20.0, clean_event_array()[200])


def test_analyze_outward_event_with_invert():
    event = PostsynapticEvent(
        array=-clean_event_array(),
        fs=FS,
        start_index=185,
        event_length=30.0,
        invert=True,
    )
    event.analyze()

    assert event["peak_index"] == 207
    assert event["baseline_index"] == 200
    assert event.amplitude() == pytest.approx(19.7729, abs=1e-3)
    assert event.est_tau() == pytest.approx(5.255, abs=5e-3)
    # est_tau_y is mirrored back into the raw (outward) frame.
    assert event["est_tau_y"] == pytest.approx(7.274, abs=1e-2)


def test_event_direction_comes_only_from_invert():
    """An outward event analyzed as inward is not found (it used to be flipped
    by a zero-referenced sign check, BUG-54)."""
    event = PostsynapticEvent(
        array=-clean_event_array(), fs=FS, start_index=185, event_length=30.0
    )
    event.analyze()

    assert event["peak_index"] == -1


def test_analyze_without_a_peak_stays_unfound():
    event = PostsynapticEvent(
        array=np.zeros(600), fs=FS, start_index=185, event_length=30.0
    )
    event.analyze()

    assert event["peak_index"] == -1


def test_event_method_returns_the_window():
    event = make_event()
    x, y = event.event()
    array = clean_event_array()

    assert x.size == 300
    assert x[0] == pytest.approx(18.5)
    assert np.array_equal(y, array[185:485])


# ---------------------------------------------------------------------------
# curve-fit decays
# ---------------------------------------------------------------------------


def test_curve_fit_decay_single_exponential_recovers_the_tau():
    event = make_event()
    event.curve_fit_decay(1, None)

    fit = event._decay_fit
    assert isinstance(fit, SExpDecay)
    assert fit.params.amplitude == pytest.approx(-20.57, rel=0.02)
    assert fit.params.tau == pytest.approx(5.0855, rel=0.02)
    assert abs(fit.params.offset) < 0.1


def test_curve_fit_decay_double_exponential_and_decay():
    event = make_event()
    event.curve_fit_decay(2, None)

    fit = event._decay_fit
    assert isinstance(fit, DExpDecay)
    # On a single-exponential event the double fit degenerates onto it
    # (tau_fast ~ tau_slow); the important part is that decay() works.
    assert fit.params.tau_slow == pytest.approx(5.0855, rel=0.02)
    x, y = event.decay()
    assert x.size == y.size
    assert x[0] == 0
    assert x[-1] == pytest.approx(5 * fit.params.tau_slow * 49 / 50, rel=1e-3)
    # predict(0) is the full model at x = 0 (offset + both amplitudes).
    assert y[0] == pytest.approx(
        fit.params.offset + fit.params.amplitude_fast + fit.params.amplitude_slow,
        rel=1e-6,
    )


def test_curve_fit_decay_type_zero_stores_no_fit():
    event = make_event()
    event.curve_fit_decay(0, None)

    assert event._decay_fit is None
    x, y = event.decay()
    assert x.size == 0
    assert y.size == 0
    xd, yd = event.decay_fit()
    assert xd.size == 0
    assert yd.size == 0
    assert not [key for key in event.data() if key.startswith("fit_")]


def test_curve_fit_decay_end_index_limits_the_fit():
    event = make_event()
    event.curve_fit_decay(1, 250)  # next event's baseline cuts the tail
    fit = event._decay_fit
    assert isinstance(fit, SExpDecay)

    assert fit.params.tau == pytest.approx(4.2, rel=0.05)


def test_curve_fit_decay_with_nan_est_tau_uses_the_full_window():
    # A 200 ms decay never returns to 25 % of the peak inside the 30 ms
    # window, so est_tau is nan and the fit covers the whole window.
    array = np.zeros(900)
    add_event(array, onset=100, amplitude=-20.0, decay_tau=200.0, length=60.0)
    event = PostsynapticEvent(array=array, fs=FS, start_index=85, event_length=30.0)
    event.analyze()

    assert np.isnan(event.est_tau())
    event.curve_fit_decay(1, None)
    fit = event._decay_fit
    assert isinstance(fit, SExpDecay)
    assert fit._fit_success
    # The bounded fit on a truncated decay degenerates towards the
    # window length; pinned loosely.
    assert fit.params.tau == pytest.approx(26.7, rel=0.1)


def test_decay_and_decay_fit_output_ranges():
    event = make_event()
    event.curve_fit_decay(1, None)
    fit = event._decay_fit
    assert isinstance(fit, SExpDecay)

    x, y = event.decay()
    assert x[0] == 0
    # endpoint=False: the last grid point is one step inside 5 tau.
    assert x[-1] == pytest.approx(5 * fit.params.tau * 49 / 50, rel=1e-3)
    # predict(0) == amplitude * exp(0) + offset.
    assert y[0] == pytest.approx(
        fit.params.amplitude + fit.params.offset,
        rel=1e-6,
    )

    # decay_fit reports the fit over the absolute acquisition time line.
    xd, yd = event.decay_fit()
    assert xd[0] == pytest.approx(20.7)
    assert xd[-1] == pytest.approx(48.4)
    assert yd[0] == pytest.approx(
        fit.params.amplitude + fit.params.offset,
        rel=1e-6,
    )


# ---------------------------------------------------------------------------
# data()
# ---------------------------------------------------------------------------


def test_data_keys_and_values():
    event = make_event()
    data = event.data()

    assert sorted(data) == [
        "amplitude_pa",
        "est_tau_ms",
        "peak_ms",
        "rise_rate_pa/ms",
        "rise_rate_pa/ms_regress",
        "rise_time_ms",
    ]
    assert data["amplitude_pa"] == pytest.approx(19.7729, abs=1e-3)
    assert data["est_tau_ms"] == pytest.approx(5.255, abs=5e-3)
    assert data["rise_time_ms"] == pytest.approx(0.7, abs=1e-6)
    assert data["rise_rate_pa/ms"] == pytest.approx(28.247, abs=1e-2)
    assert data["rise_rate_pa/ms_regress"] == pytest.approx(33.946, abs=1e-2)
    assert data["peak_ms"] == pytest.approx(20.7)


def test_data_fit_keys_with_a_single_exponential_fit():
    event = make_event()
    event.curve_fit_decay(1, None)
    data = event.data()

    assert sorted(data) == [
        "amplitude_pa",
        "est_tau_ms",
        "fit_amplitude",
        "fit_offset",
        "fit_tau",
        "peak_ms",
        "rise_rate_pa/ms",
        "rise_rate_pa/ms_regress",
        "rise_time_ms",
    ]
    assert data["fit_tau"] == pytest.approx(5.0855, rel=0.02)


def test_data_output_type_samples():
    event = make_event()
    data = event.data(output_type="samples")

    # The keys keep their legacy _ms names but carry sample values.
    assert data["est_tau_ms"] == pytest.approx(52.55, abs=0.1)
    assert data["rise_time_ms"] == pytest.approx(7)


def test_analyze_noisy_event_matches_single_event_geometry():
    array = white_noise_psd(600, seed=7) * 1.5
    add_event(array, onset=200, amplitude=-20.0, length=40.0)
    event = PostsynapticEvent(array=array, fs=FS, start_index=185, event_length=30.0)
    event.analyze()

    assert event["peak_index"] == 207
    assert event["baseline_index"] == 199
    assert event.amplitude() == pytest.approx(24.602, abs=5e-3)
    assert event.rise_time() == pytest.approx(0.8, abs=1e-6)
    assert event.est_tau() == pytest.approx(7.0, abs=5e-3)
    assert event.rise_rate_regress() == pytest.approx(35.189, abs=5e-3)


# ---------------------------------------------------------------------------
# check_event
# ---------------------------------------------------------------------------


def build_screened_event(peak_target: int, amp: float = -15.0) -> PostsynapticEvent:
    array = np.zeros(4000)
    add_event(array, onset=peak_target - 7, amplitude=amp)
    event = PostsynapticEvent(
        array=array, fs=FS, start_index=peak_target - 22, event_length=30.0
    )
    event.find_peak()
    event.find_baseline()
    event.estimate_decay()
    return event


def test_check_event_accepts_a_good_event():
    event = build_screened_event(1000)

    assert event.amplitude() == pytest.approx(14.83, abs=0.05)
    assert check_event(event, None, CRITERIA)


def test_check_event_rejects_small_amplitudes():
    event = build_screened_event(1000)

    assert not check_event(event, None, CRITERIA._replace(amp_threshold=20))


def test_check_event_rejects_rise_times_outside_the_window():
    event = build_screened_event(1000)

    assert not check_event(event, None, CRITERIA._replace(min_rise_time=10))
    assert not check_event(event, None, CRITERIA._replace(max_rise_time=0.1))


def test_check_event_rejects_short_decays():
    event = build_screened_event(1000)

    assert not check_event(event, None, CRITERIA._replace(min_decay_time=100))


def test_est_tau_measures_decay_from_the_peak():
    # Restored old-package (final_tau_x) semantics: est_tau is the decay
    # tau measured from the peak, excluding the rise, so check_event's
    # decay_rise and min_decay_time comparisons work again.
    event = make_event()

    assert event.est_tau() == pytest.approx(5.255, abs=5e-3)
    assert event.est_tau() + event.rise_time() == pytest.approx(5.955, abs=5e-3)
    assert event.est_tau() > event.rise_time()


def test_check_event_enforces_mini_spacing_to_the_previous_event():
    previous = build_screened_event(500)
    current = build_screened_event(1000)

    assert check_event(current, previous, CRITERIA)
    # 505 - 500 = 5 ms < 20 ms spacing.
    close = build_screened_event(505)
    assert not check_event(close, previous, CRITERIA._replace(mini_spacing=20))


def test_check_event_first_event_must_clear_mini_spacing_from_zero():
    # The first event is screened against prior_peak = 0, so events
    # peaking within the first mini_spacing ms are dropped.
    early = build_screened_event(40)  # peaks at 4 ms < 5 ms spacing

    assert not check_event(early, None, CRITERIA)


def test_check_event_rejects_start_after_peak():
    event = make_event()
    event["start_index"] = 300  # 30 ms, after the 20.7 ms peak

    assert not check_event(event, None, CRITERIA)


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
@pytest.mark.filterwarnings("ignore:invalid value encountered")
def test_rms_constant_array_is_nan():
    mu, rms = _rms(np.ones(100))

    assert np.isnan(mu)
    assert np.isnan(rms)


def test_find_baseline_flat_window_falls_back_to_alt_baseline():
    # A peak value of exactly zero empties the 35 % search (0 > 0 is
    # false), which routes through find_alt_baseline.
    assert find_baseline(np.zeros(50), 10, FS) == 0


def test_curve_fit_decay_nan_est_tau_with_end_index():
    # nan est_tau with an explicit end limit takes the min() branch.
    array = np.zeros(900)
    add_event(array, onset=100, amplitude=-20.0, decay_tau=200.0, length=60.0)
    event = PostsynapticEvent(array=array, fs=FS, start_index=85, event_length=30.0)
    event.analyze()
    event.curve_fit_decay(1, 250)
    fit = event._decay_fit
    assert isinstance(fit, SExpDecay)

    assert fit._fit_success


def test_check_event_decay_rise_rejects_fast_decays():
    # Restored old-package behavior: an event whose decay is faster
    # than its rise is screened out when decay_rise is set. (Under the
    # regressed baseline-anchored est_tau this branch could never fire.)
    fast = np.zeros(4000)
    add_event(fast, onset=993, amplitude=-15.0, decay_tau=1.0)
    # slope_walk's early baseline makes the rise longer than the decay.
    event = PostsynapticEvent(
        array=fast,
        fs=FS,
        start_index=978,
        event_length=30.0,
        baseline_method="slope_walk",
    )
    event.find_peak()
    event.find_baseline()
    event.estimate_decay()

    # The 1 ms decay clears min_decay_time but not decay_rise.
    assert event.est_tau() == pytest.approx(1.227, abs=5e-3)
    assert event.est_tau() > CRITERIA.min_decay_time
    assert not check_event(event, None, CRITERIA)
    assert check_event(event, None, CRITERIA._replace(decay_rise=False))


def test_check_event_min_decay_time_uses_the_decay_tau():
    # With the restored peak-anchored est_tau, min_decay_time compares
    # the decay tau itself; the regressed baseline-anchored semantics
    # let the rise inflate est_tau past such thresholds.
    event = make_event()

    assert check_event(event, None, CRITERIA._replace(min_decay_time=3))
    assert not check_event(event, None, CRITERIA._replace(min_decay_time=6))


def test_check_event_rejects_a_zero_amplitude_event():
    # BUG-52: peak and baseline at the same value; the decay tau is NaN.
    event = make_event()
    event["baseline_index"] = event["peak_index"]
    event.estimate_decay()

    assert np.isnan(event.est_tau())
    assert not check_event(event, None, CRITERIA)


@pytest.mark.parametrize(
    ("fs", "ignored"), [(2500.0, 2), (5000.0, 5), (10000.0, 10), (50000.0, 10)]
)
def test_event_peak_search_ignores_1_ms_up_to_10_samples(monkeypatch, fs, ignored):
    """BUG-56: it was 10 samples at every rate, i.e. 2 ms at 5 kHz."""
    seen = []

    def spy(array, fs, adjust_pos):
        seen.append(adjust_pos)
        return -1

    monkeypatch.setattr("clampsuite.functions.mspsc.event.find_peak", spy)
    PostsynapticEvent(np.zeros(5000), fs, 100, 30).find_peak()
    assert seen == [ignored]
