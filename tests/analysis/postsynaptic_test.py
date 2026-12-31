"""Tests for the postsynaptic (mini/spontaneous PSC) analysis tier (C8g).

Synthetic acquisitions (fs = 10 kHz) carry six PSCs built with ``create_template``
(rise 0.5 ms, decay 5 ms, 20 pA, no spacer) at fixed onsets, on seeded Gaussian
noise (0.5 pA). Inward events are negative-going; outward events (``invert=True``)
are positive-going.

Regressions pinned here:

- outward-current detection (commit 95ac9a0): ``invert=True`` finds every outward
  event and measures it in the raw frame;
- the template's sign is derived from ``invert`` — before C8g a template of the
  wrong sign left deconvolution to detect side-lobes and template matching to
  detect nothing;
- ``template_match`` detections align to the event onset (``mode="same"`` put them
  past the event peak, so every candidate failed screening);
- screening measures ``mini_spacing`` from the last *accepted* event;
- ``acq_length_s`` is in seconds; empty and single-event acquisitions/epochs
  produce NaN/0 summaries instead of crashing or warning.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clampsuite.analysis.postsynaptic import acq as psc_acq
from clampsuite.analysis.postsynaptic.acq import (
    PostSynapticAcquisition,
    PostSynapticAcquisitionConfig,
)
from clampsuite.analysis.postsynaptic.epoch import PostSynapticConfig, PostSynapticEpoch
from clampsuite.analysis.registry import AnalysisRegistry
from clampsuite.functions.template_psc import TemplateParams, create_template
from clampsuite.loader import JSONLoader
from clampsuite.loader.acquisition_data import AcquisitionData
from clampsuite.preprocess.filter import FIRFilter
from clampsuite.preprocess.resample import BSpline, Decimate, Polyphase

FS = 10000.0
S_R_C = FS / 1000
N = 20000
ONSETS = [2000, 5000, 8000, 11000, 14000, 17000]
EVENT_AMP = 20.0
DECAY_TAU_MS = 5.0
METHODS = ["weiner", "fft", "template_match"]

# The empty-acquisition fixture is an all-zero trace; ``find_events``' trimmed rms
# of it is the empty-slice NaN pinned in the C8b mspsc tests.
EMPTY_SLICE = pytest.mark.filterwarnings(
    "ignore:Mean of empty slice:RuntimeWarning",
    "ignore:invalid value encountered:RuntimeWarning",
)


def psc_trace(sign: int = -1, onsets=ONSETS, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.5, N)
    kernel = create_template(
        amplitude=sign * EVENT_AMP,
        rise_tau=0.5,
        decay_tau=DECAY_TAU_MS,
        spacer=0,
        length=40,
    )
    for onset in onsets:
        y[onset : onset + kernel.size] += kernel[: N - onset]
    return y


def make_acq(array: np.ndarray, acq_number: int = 1) -> AcquisitionData:
    return AcquisitionData(
        acq_number=acq_number,
        array=array,
        epoch=0,
        name=f"psc_{acq_number}",
        pulse_pattern=0,
        rc_amp=0.0,
        rc_check_pulse_end_index=0,
        rc_check_pulse_start_index=0,
        _fs=FS,
        time_stamp=0.0,
        pulse_segments=[],
        units="pA",
    )


def analyzed(array: np.ndarray, **config) -> PostSynapticAcquisition:
    acq = PostSynapticAcquisition(acq_data=make_acq(array))
    acq.analyze(PostSynapticAcquisitionConfig(**config))
    return acq


def peak_indices(acq: PostSynapticAcquisition) -> list[int]:
    return [int(event["peak_index"]) for event in acq._events]


def assert_one_peak_per_onset(acq: PostSynapticAcquisition):
    peaks = peak_indices(acq)
    assert len(peaks) == len(ONSETS)
    # The template peaks ~1 ms after its onset; noise moves it a few samples.
    for onset, peak in zip(ONSETS, peaks, strict=True):
        assert onset < peak <= onset + 15


# ---------------------------------------------------------------------------
# Registry and config
# ---------------------------------------------------------------------------


def test_registry_and_keys():
    assert PostSynapticAcquisition.analysis_key() == "psc"
    assert PostSynapticAcquisitionConfig.analysis_key() == "psc"
    assert PostSynapticConfig.analysis_key() == "psc"
    assert PostSynapticEpoch.analysis_key() == "psc"
    assert AnalysisRegistry.get_epoch("psc") is PostSynapticEpoch


@pytest.mark.parametrize(("invert", "expected"), [(False, -15.0), (True, 15.0)])
@pytest.mark.parametrize("amplitude", [15.0, -15.0])
def test_template_sign_follows_invert(invert, expected, amplitude):
    config = PostSynapticAcquisitionConfig(
        template_params=TemplateParams(amplitude=amplitude), invert=invert
    )
    signed = PostSynapticAcquisition._signed_template(config)
    assert signed.amplitude == expected
    assert signed.decay_tau == config.template_params.decay_tau


@pytest.mark.parametrize("baseline_method", ["slope_walk", "climb"])
def test_baseline_method_reaches_every_event(baseline_method):
    acq = analyzed(psc_trace(-1), baseline_method=baseline_method)

    assert acq._events
    for event in acq._events:
        assert event.baseline_method == baseline_method


def test_events_do_not_depend_on_the_holding_current():
    """BUG-54: same events, peaks and baselines at any constant offset, with
    each baseline within 0.5 ms of its synthetic onset."""
    results = []
    for offset in [0.0, -5.0, -100.0, -300.0, 5.0, 40.0]:
        acq = analyzed(psc_trace(-1) + offset)
        results.append(
            [(int(e["baseline_index"]), int(e["peak_index"])) for e in acq._events]
        )

    assert all(result == results[0] for result in results)
    for onset, (baseline, _) in zip(ONSETS, results[0], strict=True):
        assert abs(baseline - onset) <= 5


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_inward_events_detected(method):
    acq = analyzed(psc_trace(-1), method=method)

    assert_one_peak_per_onset(acq)
    for event in acq._events:
        assert acq.acq_data.acquisition[event["peak_index"]] < -10
        assert event["baseline_index"] < event["peak_index"]


def test_fast_events_are_kept_unless_decay_rise_is_on():
    """Low-pass filtered PV-like events (0.8 ms decay) decay about as fast as
    they rise; the default keeps them, ``decay_rise=True`` rejects them."""
    trace = np.random.default_rng(0).normal(0, 0.5, N)
    kernel = create_template(
        amplitude=-EVENT_AMP, rise_tau=0.5, decay_tau=0.8, spacer=0, length=40
    )
    for onset in ONSETS:
        trace[onset : onset + kernel.size] += kernel
    low_pass = FIRFilter(order=351, high_pass=None, low_pass=600, low_width=100)
    trace = low_pass(trace, FS)

    assert_one_peak_per_onset(analyzed(trace))
    assert len(analyzed(trace, decay_rise=True)._events) < len(ONSETS)


@pytest.mark.parametrize("low_pass", [600, 1000, 2000])
def test_fast_rising_events_are_kept_at_any_low_pass(low_pass):
    """A 0.3 ms rise tau survives the default ``min_rise_time`` whatever the
    cutoff; at 2 kHz the old 0.5 ms default rejected nearly all of them."""
    trace = np.random.default_rng(0).normal(0, 1.0, N)
    kernel = create_template(
        amplitude=-EVENT_AMP, rise_tau=0.3, decay_tau=1.2, spacer=0, length=40
    )
    for onset in ONSETS:
        trace[onset : onset + kernel.size] += kernel
    fir = FIRFilter(order=351, high_pass=None, low_pass=low_pass, low_width=100)

    assert_one_peak_per_onset(analyzed(fir(trace, FS)))
    if low_pass == 2000:
        old_default = analyzed(fir(trace, FS), min_rise_time=0.5)
        assert len(old_default._events) < len(ONSETS)


@pytest.mark.parametrize("method", METHODS)
def test_outward_events_detected_with_invert(method):
    """Regression for the outward-current fix (95ac9a0)."""
    acq = analyzed(psc_trace(+1), method=method, invert=True)

    assert_one_peak_per_onset(acq)
    array = acq.acq_data.acquisition
    for event in acq._events:
        assert array[event["peak_index"]] > array[event["baseline_index"]] + 10
    _, event_data = acq.data()
    np.testing.assert_allclose(event_data["amplitude_pa"], EVENT_AMP, atol=4)
    np.testing.assert_allclose(event_data["est_tau_ms"], DECAY_TAU_MS, atol=1.5)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sign, invert", [(-1, False), (+1, True)])
def test_template_amplitude_sign_does_not_change_detection(method, sign, invert):
    results = [
        peak_indices(
            analyzed(
                psc_trace(sign),
                method=method,
                invert=invert,
                template_params=TemplateParams(amplitude=amplitude),
            )
        )
        for amplitude in (15.0, -15.0)
    ]
    assert results[0] == results[1]
    assert len(results[0]) == len(ONSETS)


def test_template_match_detects_at_the_event_onset(monkeypatch):
    """The correlation peak lands at onset - spacer, before the event peak."""
    seen = {}
    original = psc_acq.find_events

    def spy(output, *args):
        peaks = original(output, *args)
        seen["peaks"] = peaks
        return peaks

    monkeypatch.setattr(psc_acq, "find_events", spy)
    acq = analyzed(psc_trace(-1), method="template_match")

    spacer = int(TemplateParams().spacer * S_R_C)
    for onset in ONSETS:
        nearest = seen["peaks"][np.argmin(np.abs(seen["peaks"] - onset))]
        assert abs(nearest - (onset - spacer)) <= 5
    assert_one_peak_per_onset(acq)


def test_screening_spaces_from_the_last_accepted_event(monkeypatch):
    calls = []
    accepted = []

    def reject_every_other(event, previous, criteria):
        calls.append(previous)
        keep = len(calls) % 2 == 1
        if keep:
            accepted.append(event)
        return keep

    monkeypatch.setattr(psc_acq.create_events, "check_event", reject_every_other)
    acq = analyzed(psc_trace(-1))

    assert calls[0] is None
    # Each candidate is compared with the last accepted event, never with the
    # rejected candidate just before it.
    for index in range(1, len(calls)):
        assert calls[index] is accepted[(index - 1) // 2]
    assert acq._events == accepted


def test_events_too_close_to_the_end_are_skipped():
    # 30 ms windows cannot fit after an onset 2 ms before the end.
    acq = analyzed(psc_trace(-1, onsets=[5000, N - 20]))
    assert peak_indices(acq) == [peak_indices(acq)[0]]
    assert 5000 < peak_indices(acq)[0] <= 5015


# ---------------------------------------------------------------------------
# Plot helpers and decay fits
# ---------------------------------------------------------------------------


def test_plot_helpers_shapes():
    acq = analyzed(psc_trace(-1))
    n_events = len(ONSETS)
    window = int(30 * S_R_C)

    x, y = acq.events()
    assert x.shape == y.shape == (n_events, window)
    px, py = acq.peaks()
    bx, by = acq.baselines()
    assert px.shape == py.shape == bx.shape == by.shape == (n_events,)
    np.testing.assert_allclose(px, np.array(peak_indices(acq)) / S_R_C)
    assert np.all(bx < px)
    assert np.all(py < by)


@pytest.mark.parametrize(
    ("fit_type", "fit_keys"),
    [(0, set()), (1, {"fit_amplitude", "fit_tau", "fit_offset"})],
)
def test_curve_fit_decay_adds_fit_columns(fit_type, fit_keys):
    acq = analyzed(psc_trace(-1), curve_fit_decay=fit_type)
    _, event_data = acq.data()

    assert {k for k in event_data if k.startswith("fit_")} == fit_keys
    if fit_type:
        np.testing.assert_allclose(event_data["fit_tau"], DECAY_TAU_MS, atol=1.5)
        x, y = acq._events[0].decay()
        assert x.size == y.size > 0


# ---------------------------------------------------------------------------
# data()
# ---------------------------------------------------------------------------


def test_data_requires_analysis():
    acq = PostSynapticAcquisition(acq_data=make_acq(psc_trace(-1)))
    with pytest.raises(ValueError, match="Run analysis first"):
        acq.data()


def test_data_acquisition_summary():
    acq = analyzed(psc_trace(-1))
    acq_data, event_data = acq.data()

    assert acq_data["acq_length_s"] == pytest.approx(N / FS)
    assert acq_data["acq_number"] == 1
    assert acq_data["freq_hz"] == pytest.approx(len(ONSETS) / (N / FS))
    assert acq_data["iei_ms"] == pytest.approx(300, abs=1)
    assert acq_data["exp(log(iei_ms))"] == pytest.approx(300, abs=1)
    assert acq_data["amplitude_pa"] == pytest.approx(EVENT_AMP, abs=3)
    assert acq_data["amplitude_pa_log"] <= acq_data["amplitude_pa"]
    for key in ("est_tau_ms", "rise_time_ms", "rise_rate_pa/ms"):
        assert np.isfinite(acq_data[key]) and acq_data[key] > 0
    np.testing.assert_array_equal(event_data["acq_number"], [1] * len(ONSETS))
    assert np.all(np.diff(event_data["peak_ms"]) > 0)


def test_data_output_type_samples_and_format_keys():
    acq = analyzed(psc_trace(-1))
    _, ms = acq.data()
    _, samples = acq.data(output_type="samples")
    np.testing.assert_allclose(samples["rise_time_ms"], ms["rise_time_ms"] * S_R_C)

    acq_data, event_data = acq.data(format_keys=True)
    assert {"Acq Length (s)", "Freq (Hz)", "IEI (ms)", "Acq Number"} <= set(acq_data)
    assert {"Amplitude (pA)", "Peak (ms)", "Est Tau (ms)"} <= set(event_data)


def test_single_event_gives_nan_iei_without_warnings():
    acq = analyzed(psc_trace(-1, onsets=[5000]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        acq_data, _ = acq.data()

    assert len(acq._events) == 1
    assert np.isnan(acq_data["iei_ms"])
    assert np.isnan(acq_data["exp(log(iei_ms))"])
    assert acq_data["amplitude_pa"] > 0


@EMPTY_SLICE
@pytest.mark.parametrize("format_keys", [False, True])
def test_no_events_gives_zero_frequency(format_keys):
    acq = analyzed(np.zeros(N))
    acq_data, event_data = acq.data(format_keys=format_keys)

    assert len(acq._events) == 0
    assert dict(event_data) == {}
    freq = "Freq (Hz)" if format_keys else "freq_hz"
    length = "Acq Length (s)" if format_keys else "acq_length_s"
    assert acq_data[freq] == 0.0
    assert acq_data[length] == pytest.approx(N / FS)
    x, y = acq.events()
    assert x.size == y.size == 0


# ---------------------------------------------------------------------------
# Epoch
# ---------------------------------------------------------------------------


def test_epoch_curve_fit_decay_is_deprecated():
    """Only the setting in acquisition_config turns on the fit (BUG-76)."""
    with pytest.warns(FutureWarning, match="acquisition_config") as record:
        config = PostSynapticConfig(curve_fit_decay=1)
    assert record[0].filename.endswith("postsynaptic_test.py")
    assert config == PostSynapticConfig()


def run_epoch(arrays: dict[int, np.ndarray], **config) -> PostSynapticEpoch:
    epoch = PostSynapticEpoch(
        config=PostSynapticConfig(
            acquisition_config=PostSynapticAcquisitionConfig(**config)
        )
    )
    epoch.load_acquisitions(3, {k: make_acq(v, k) for k, v in arrays.items()})
    epoch.analyze()
    epoch.features()
    return epoch


def test_epoch_tables():
    epoch = run_epoch({1: psc_trace(-1, seed=0), 2: psc_trace(-1, seed=1)})

    assert epoch.epoch_id == 3
    events = epoch.df_dict["Event Parameters"]
    acqs = epoch.df_dict["Acq Parameters"]
    params = epoch.df_dict["Epoch Parameters"]
    assert isinstance(params, pd.DataFrame) and len(params) == 1

    assert len(events) == 2 * len(ONSETS)
    assert sorted(events["Acq Number"].unique()) == [1, 2]
    assert list(acqs["Acq Number"]) == [1, 2]
    # IEIs are within acquisitions: the jump between acquisitions is excluded.
    assert params["IEI (ms)"].iloc[0] == pytest.approx(300, abs=1)
    assert params["Freq (Hz)"].iloc[0] == pytest.approx(len(ONSETS) / (N / FS))
    assert params["Total time (s)"].iloc[0] == pytest.approx(2 * N / FS)
    assert params["Amplitude (pA)"].iloc[0] == pytest.approx(
        events["Amplitude (pA)"].mean()
    )
    assert "Acq Number" not in params


@EMPTY_SLICE
def test_epoch_with_an_empty_acquisition():
    epoch = run_epoch({1: psc_trace(-1), 2: np.zeros(N)})
    params = epoch.df_dict["Epoch Parameters"]

    # The empty acquisition counts as 0 Hz instead of being skipped.
    assert params["Freq (Hz)"].iloc[0] == pytest.approx(len(ONSETS) / (N / FS) / 2)
    assert params["IEI (ms)"].iloc[0] == pytest.approx(300, abs=1)
    x, y = epoch.events()
    assert y.shape == (len(ONSETS), int(30 * S_R_C))
    assert epoch.avg_event().shape == (int(30 * S_R_C),)


@EMPTY_SLICE
def test_epoch_without_any_events():
    epoch = run_epoch({1: np.zeros(N), 2: np.zeros(N)})
    params = epoch.df_dict["Epoch Parameters"]

    assert epoch.df_dict["Event Parameters"].empty
    assert len(params) == 1
    assert np.isnan(params["IEI (ms)"].iloc[0])
    assert params["Freq (Hz)"].iloc[0] == 0.0
    assert params["Total time (s)"].iloc[0] == pytest.approx(2 * N / FS)
    x, y = epoch.events()
    assert x.size == y.size == 0
    assert epoch.avg_event().size == 0


def test_avg_event():
    epoch = run_epoch({1: psc_trace(-1, seed=0), 2: psc_trace(-1, seed=1)})
    _, y = epoch.events()

    np.testing.assert_allclose(epoch.avg_event(), y.mean(axis=0))
    scaled = epoch.avg_event(scale=True)
    assert scaled.shape == (int(30 * S_R_C),)
    assert scaled[:150].min() >= 0 and scaled[:150].max() <= 1
    assert np.argmin(scaled) == np.argmin(epoch.avg_event())


def test_analyze_without_config_uses_defaults():
    acq = PostSynapticAcquisition(acq_data=make_acq(psc_trace(-1)))
    acq.analyze(None)

    assert acq._config == PostSynapticAcquisitionConfig()
    assert acq._config.baseline_method == "climb"
    assert_one_peak_per_onset(acq)


# ---------------------------------------------------------------------------
# BUG-52: one unmeasurable candidate must not abort the acquisition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("curve_fit_decay", [0, 1])
@pytest.mark.parametrize("baseline_method", ["slope_walk", "climb"])
def test_noisy_recording_analyzes(baseline_method, curve_fit_decay):
    """AD0_343 (noisy, rejected by the owner) used to raise on a noise
    candidate whose peak and baseline had the same value."""
    path = Path(__file__).parents[1] / "data/json/2024_03_20_8"
    epochs = JSONLoader(callback_func=lambda _: None).load_files(
        [path / "2024_03_20_8_AD0_343.json"]
    )
    acq = PostSynapticAcquisition(acq_data=epochs[8][343])
    config = PostSynapticAcquisitionConfig(
        baseline_method=baseline_method, curve_fit_decay=curve_fit_decay
    )

    acq.analyze(config)

    _, event_data = acq.data()
    assert len(event_data["amplitude_pa"]) > 0
    assert (event_data["amplitude_pa"] > config.amp_threshold).all()


# ---------------------------------------------------------------------------
# C8k: measuring given event positions (curated events)
# ---------------------------------------------------------------------------

# Window starts 1 ms before each onset, like a saved detection position.
POSITIONS = [onset - 10 for onset in ONSETS]


def analyzed_at(
    array: np.ndarray, positions, preprocessor=None, **config
) -> PostSynapticAcquisition:
    acq_data = make_acq(array)
    if preprocessor is not None:
        acq_data.add_preprocessor(preprocessor)
    acq = PostSynapticAcquisition(acq_data=acq_data)
    acq.analyze(PostSynapticAcquisitionConfig(**config), positions)
    return acq


@pytest.mark.parametrize("sign, invert", [(-1, False), (+1, True)])
def test_given_positions_measure_like_detected_events(sign, invert):
    detected = analyzed(psc_trace(sign), invert=invert)
    given = analyzed_at(psc_trace(sign), POSITIONS, invert=invert)

    assert peak_indices(given) == peak_indices(detected)
    assert [int(e["start_index"]) for e in given._events] == POSITIONS
    _, given_data = given.data()
    _, detected_data = detected.data()
    assert set(given_data) == set(detected_data)
    np.testing.assert_allclose(
        given_data["amplitude_pa"], detected_data["amplitude_pa"]
    )


def test_given_positions_skip_detection_and_screening(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("given positions must not be detected or screened")

    for name in ("deconvolve_array", "template_match", "find_events"):
        monkeypatch.setattr(psc_acq, name, fail)
    monkeypatch.setattr(psc_acq.create_events, "check_event", fail)

    assert_one_peak_per_onset(analyzed_at(psc_trace(-1), POSITIONS))


def test_events_that_fail_screening_are_kept_when_given():
    criteria = {"amp_threshold": 1000, "min_rise_time": 100, "mini_spacing": 1000}
    assert analyzed(psc_trace(-1), **criteria)._events == []
    assert_one_peak_per_onset(analyzed_at(psc_trace(-1), POSITIONS, **criteria))


def test_only_the_given_events_are_measured():
    acq = analyzed_at(psc_trace(-1), POSITIONS[1:3])
    assert len(acq._events) == 2
    acq_data, _ = acq.data()
    assert acq_data["freq_hz"] == pytest.approx(2 / (N / FS))


@pytest.mark.parametrize("empty", [[], (), np.array([], dtype=int)])
def test_no_given_positions_means_no_events(empty):
    acq = analyzed_at(psc_trace(-1), empty)
    acq_data, event_data = acq.data()
    assert acq._events == []
    assert acq_data["freq_hz"] == 0.0
    assert dict(event_data) == {}


def test_given_positions_can_be_unsorted():
    acq = analyzed_at(psc_trace(-1), POSITIONS[::-1])
    assert_one_peak_per_onset(acq)


def test_given_events_are_ordered_by_peak(monkeypatch):
    """Two stacked windows can find their peaks in swapped order; intervals and
    decay-fit bounds need the events in peak order."""
    peaks = {4990: 5160, 5140: 5010}

    def swapped(event):
        event["peak_index"] = peaks[event["start_index"]]

    monkeypatch.setattr(psc_acq.PostsynapticEvent, "find_peak", swapped)
    monkeypatch.setattr(
        psc_acq.PostsynapticEvent,
        "find_baseline",
        lambda event: event.__setitem__("baseline_index", event["peak_index"] - 10),
    )
    acq = analyzed_at(psc_trace(-1, onsets=[5000, 5150]), [4990, 5140])
    assert peak_indices(acq) == [5010, 5160]


def test_position_too_close_to_the_end_is_dropped_with_a_warning():
    trace = psc_trace(-1)
    window = int(30 * S_R_C)
    # The last position whose window fits is accepted without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyzed_at(trace, [POSITIONS[0], N - window])
    with pytest.warns(UserWarning, match=rf"\[{N - window + 1}\].*end of the trace"):
        acq = analyzed_at(trace, [*POSITIONS, N - window + 1])
    assert_one_peak_per_onset(acq)


def test_position_without_a_peak_is_dropped_with_a_warning():
    trace = np.zeros(N)
    with pytest.warns(UserWarning, match=r"Acquisition 1: .*\[100\].*no peak"):
        acq = analyzed_at(trace, [100])
    assert acq._events == []


def test_positions_with_the_same_peak_keep_the_first():
    with pytest.warns(UserWarning, match=rf"\[{POSITIONS[0] + 3}\].*same peak"):
        acq = analyzed_at(psc_trace(-1), [POSITIONS[0] + 3, *POSITIONS])
    assert_one_peak_per_onset(acq)
    assert acq._events[0]["start_index"] == POSITIONS[0]


@pytest.mark.parametrize("position", [-1, N])
def test_position_outside_the_trace_raises(position):
    with pytest.raises(ValueError, match="outside the trace"):
        analyzed_at(psc_trace(-1), [POSITIONS[0], position])


@pytest.mark.parametrize("positions", [[199.5, 499.0], [[1990, 4990]]])
def test_positions_must_be_a_flat_list_of_sample_indices(positions):
    with pytest.raises(ValueError, match="1-D sequence of sample indices"):
        analyzed_at(psc_trace(-1), positions)


def test_failed_analysis_keeps_the_previous_result():
    acq = analyzed_at(psc_trace(-1), POSITIONS)
    with pytest.raises(ValueError):
        acq.analyze(PostSynapticAcquisitionConfig(), [N])
    assert_one_peak_per_onset(acq)


@pytest.mark.parametrize(
    "resample", [BSpline(order=4), Polyphase(up=8, down=2), Decimate(q=2)]
)
def test_given_positions_are_scaled_when_resampled(resample):
    """Positions are raw sample indices; times in ms do not change. After
    decimating, the peaks are within 10 samples of the window start (BUG-56)."""
    acq = analyzed_at(psc_trace(-1), POSITIONS, preprocessor=resample)
    multiplier = resample.fs_multiplier

    assert acq.acq_data.fs == FS * multiplier
    assert [int(e["start_index"]) for e in acq._events] == [
        round(i * multiplier) for i in POSITIONS
    ]
    peaks_ms, _ = acq.peaks()
    reference_ms, _ = analyzed_at(psc_trace(-1), POSITIONS).peaks()
    np.testing.assert_allclose(peaks_ms, reference_ms, atol=0.5)


@pytest.mark.parametrize("curve_fit_decay", [0, 1])
def test_closely_stacked_events_are_measured(curve_fit_decay):
    """Events closer than ``mini_spacing`` never reached the decay fit before."""
    trace = psc_trace(-1, onsets=[5000, 5015])
    acq = analyzed_at(trace, [4990, 5014], curve_fit_decay=curve_fit_decay)
    _, event_data = acq.data()
    assert len(acq._events) == 2
    assert np.isfinite(event_data["amplitude_pa"]).all()


def test_epoch_measures_given_positions_and_detects_the_rest():
    epoch = PostSynapticEpoch(config=PostSynapticConfig())
    epoch.load_acquisitions(
        3, {k: make_acq(psc_trace(-1, seed=k), k) for k in (1, 2, 3)}
    )
    epoch.analyze({1: POSITIONS[:2], 2: []})
    epoch.features()

    counts = epoch.df_dict["Event Parameters"]["Acq Number"].value_counts()
    assert counts.to_dict() == {1: 2, 3: len(ONSETS)}
    freq = epoch.df_dict["Acq Parameters"].set_index("Acq Number")["Freq (Hz)"]
    assert freq[2] == 0.0


def test_epoch_rejects_positions_for_unknown_acquisitions():
    epoch = PostSynapticEpoch(config=PostSynapticConfig())
    epoch.load_acquisitions(3, {1: make_acq(psc_trace(-1))})
    with pytest.raises(ValueError, match=r"\[7\] are not in epoch 3"):
        epoch.analyze({7: POSITIONS})


# ---------------------------------------------------------------------------
# Hand edits (C8l)
# ---------------------------------------------------------------------------


def snapshot(acq: PostSynapticAcquisition) -> pd.DataFrame:
    """Every reported event value."""
    return pd.DataFrame(acq.data()[1])


def assert_unchanged(acq: PostSynapticAcquisition, ids, table):
    assert acq.event_ids() == ids
    pd.testing.assert_frame_equal(snapshot(acq), table)


def assert_matches_a_fresh_fit(acq: PostSynapticAcquisition):
    """Edited events have the values they get when measured from scratch."""
    table = snapshot(acq)
    fit_type = acq._events[0]._fit_type
    for event, end in zip(acq._events, acq._fit_ends(acq._events), strict=True):
        event.estimate_decay()
        event.curve_fit_decay(fit_type, end)
    pd.testing.assert_frame_equal(snapshot(acq), table)


@pytest.mark.parametrize("fit_type", [0, 1, 2])
@pytest.mark.parametrize(("sign", "invert"), [(-1, False), (1, True)])
def test_removed_event_can_be_added_back(sign, invert, fit_type):
    acq = analyzed(psc_trace(sign), invert=invert, curve_fit_decay=fit_type)
    before = snapshot(acq)
    start = int(acq.get_event(2)["start_index"])

    acq.remove_event(2)
    assert acq.event_ids() == [0, 1, 3, 4, 5]
    assert len(snapshot(acq)) == 5
    assert_matches_a_fresh_fit(acq)

    # Back in its place, with a new id.
    assert acq.add_event(start) == 6
    assert acq.event_ids() == [0, 1, 6, 3, 4, 5]
    pd.testing.assert_frame_equal(snapshot(acq), before)


def test_added_event_is_not_screened():
    acq = analyzed(psc_trace(), amp_threshold=100)
    assert acq.event_ids() == []
    acq.add_event(ONSETS[1] - 20)
    assert acq.data()[0]["freq_hz"] == pytest.approx(0.5)


def test_moved_peak_and_baseline_update_every_value():
    acq = analyzed(psc_trace(), curve_fit_decay=1)
    before = snapshot(acq)
    event = acq.get_event(3)
    peak, baseline = int(event["peak_index"]), int(event["baseline_index"])

    acq.update_event(3, peak_index=peak + 5, baseline_index=baseline - 4)
    after = snapshot(acq)
    trace = acq.acq_data.acquisition
    assert after["peak_ms"][3] == pytest.approx((peak + 5) / S_R_C)
    assert after["rise_time_ms"][3] == pytest.approx((peak - baseline + 9) / S_R_C)
    assert after["amplitude_pa"][3] == pytest.approx(
        abs(trace[peak + 5] - trace[baseline - 4])
    )
    assert after["fit_tau"][3] != before["fit_tau"][3]
    assert_matches_a_fresh_fit(acq)

    # Undoing the edit restores the original numbers.
    acq.update_event(3, peak_index=peak, baseline_index=baseline)
    assert_unchanged(acq, list(range(6)), before)


def test_baseline_edit_refits_the_previous_event():
    """The previous decay fit ends at this event's baseline."""
    acq = analyzed(psc_trace(onsets=[2000, 5000, 5200, 9000]), curve_fit_decay=1)
    before = snapshot(acq)["fit_tau"]
    acq.update_event(2, baseline_index=int(acq.get_event(1)["peak_index"]) + 30)
    assert snapshot(acq)["fit_tau"][1] != before[1]
    assert_matches_a_fresh_fit(acq)


def test_events_stay_ordered_when_a_peak_moves_past_another():
    acq = analyzed(psc_trace(onsets=[2000, 5000, 5100, 9000]))
    acq.update_event(1, peak_index=int(acq.get_event(2)["peak_index"]) + 20)
    assert acq.event_ids() == [0, 2, 1, 3]
    assert peak_indices(acq) == sorted(peak_indices(acq))


def test_baseline_may_lie_before_the_event_window():
    acq = analyzed(psc_trace())
    start = int(acq.get_event(1)["start_index"])
    acq.update_event(1, baseline_index=start - 50)
    assert acq.get_event(1)["baseline_index"] == start - 50


def test_invalid_moves_leave_the_event_unchanged():
    acq = analyzed(psc_trace(), curve_fit_decay=1)
    before = snapshot(acq)
    event = acq.get_event(1)
    peak, baseline = int(event["peak_index"]), int(event["baseline_index"])
    for move, message in [
        ({"peak_index": baseline}, "before the peak"),
        ({"peak_index": baseline - 1}, "before the peak"),
        ({"baseline_index": peak}, "before the peak"),
        ({"peak_index": int(event["end_index"])}, "outside the event window"),
        ({"peak_index": int(event["start_index"]) - 1}, "outside the event window"),
        ({"baseline_index": -1}, "before the start of the trace"),
        ({"peak_index": peak + 2, "baseline_index": peak + 3}, "before the peak"),
    ]:
        with pytest.raises(ValueError, match=message):
            acq.update_event(1, **move)
    with pytest.raises(TypeError):
        acq.update_event(1, peak_index=peak + 0.5)  # ty: ignore[invalid-argument-type]
    assert_unchanged(acq, list(range(6)), before)
    assert not acq.edited


def test_peak_at_the_window_end_has_no_decay():
    acq = analyzed(psc_trace(), curve_fit_decay=1)
    acq.update_event(1, peak_index=int(acq.get_event(1)["end_index"]) - 1)
    table = snapshot(acq)
    assert np.isnan(table["est_tau_ms"][1])
    assert np.isnan(table["fit_tau"][1])


def test_two_events_cannot_share_a_peak():
    acq = analyzed(psc_trace(onsets=[2000, 5000, 5100, 9000]))
    before = snapshot(acq)
    ids = acq.event_ids()
    with pytest.raises(ValueError, match="belongs to event 2"):
        acq.update_event(1, peak_index=int(acq.get_event(2)["peak_index"]))
    with pytest.raises(ValueError, match="belongs to event 0"):
        acq.add_event(int(acq.get_event(0)["start_index"]))
    assert_unchanged(acq, ids, before)


@pytest.mark.parametrize(
    ("index", "message"),
    [(-1, "outside"), (N, "outside"), (N - 100, "too close to the end")],
)
def test_unusable_added_position_raises(index, message):
    acq = analyzed(psc_trace())
    before = snapshot(acq)
    with pytest.raises(ValueError, match=message):
        acq.add_event(index)
    assert_unchanged(acq, list(range(6)), before)


def test_unknown_event_id_raises():
    acq = analyzed(psc_trace())
    for edit in (acq.get_event, acq.remove_event, acq.update_event):
        with pytest.raises(ValueError, match="has no event 99"):
            edit(99)


def test_edits_need_an_analysis():
    acq = PostSynapticAcquisition(acq_data=make_acq(psc_trace()))
    with pytest.raises(ValueError, match="Run analysis first"):
        acq.add_event(ONSETS[0])


def test_edits_are_refused_after_the_trace_changed():
    acq = analyzed(psc_trace())
    acq.acq_data.gain = 1.0  # not a change
    acq.remove_event(0)
    acq.acq_data.gain = 2.0
    with pytest.raises(ValueError, match="trace changed"):
        acq.remove_event(1)


def test_added_index_is_in_samples_of_the_resampled_trace():
    acq = PostSynapticAcquisition(acq_data=make_acq(psc_trace()))
    acq.acq_data.add_preprocessor(BSpline(order=2))
    acq.analyze(None, event_positions=[])
    acq.add_event(2 * (ONSETS[1] - 20))
    assert acq.peaks()[0][0] == pytest.approx(ONSETS[1] / S_R_C, abs=1.5)


def test_reanalysis_discards_edits_with_a_warning():
    acq = analyzed(psc_trace())
    before = snapshot(acq)
    acq.remove_event(0)
    assert acq.edited
    with pytest.warns(UserWarning, match="hand edits are discarded"):
        acq.analyze(PostSynapticAcquisitionConfig())
    assert not acq.edited
    assert_unchanged(acq, list(range(6)), before)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        acq.analyze(PostSynapticAcquisitionConfig())
