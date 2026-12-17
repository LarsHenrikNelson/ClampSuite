"""Tests for the spontaneous (loose-patch) spike analysis tier (C8h).

Synthetic acquisitions (fs = 20 kHz, 5 s) carry twelve biphasic extracellular
spikes — a 60 pA trough (Gaussian, sd 0.3 ms, centred 1.0 ms after onset) followed
by a 20 pA positive peak (sd 0.5 ms, centred 1.8 ms) — every 400 ms on seeded
Gaussian noise (2 pA).

Regressions pinned here:

- the amplitude gate is measured from the median, so the holding current does
  not change which spikes are found (before C8h, -100 pA holding found none and a
  positive offset disabled the gate);
- the minimum trough width is in ms (``min_width``), not a hard-coded 10 samples,
  so the same spike is found at 10, 20 and 50 kHz;
- ``presence`` uses ``nbins`` bins (uniform firing reads 1.0, not 0.9), defaults
  ``max_time`` to the last spike (was the first), ignores empty bins in the
  modulation index (was NaN with RuntimeWarnings), and ``data("samples")`` bins
  over the recording in samples (was ms);
- ``SpontaneousSpikeEpoch.features()`` builds its tables (it crashed on the 2-D
  waveforms and on ``pd.DataFrame`` of a list of DataFrames).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from clampsuite.analysis.registry import AnalysisRegistry
from clampsuite.analysis.spontaneous_spikes.acq import (
    SpontaneousSpikeAcquisition,
    SpontaneousSpikeAcquisitionConfig,
)
from clampsuite.analysis.spontaneous_spikes.epoch import (
    SpontaneousSpikeConfig,
    SpontaneousSpikeEpoch,
)
from clampsuite.functions.spontaneous_spikes import (
    find_spikes,
    presence,
    waveform_features,
)
from clampsuite.functions.spontaneous_spikes.spike_metrics import modulation_index
from clampsuite.loader.acquisition_data import AcquisitionData

FS = 20000.0
DURATION_S = 5.0
SPACING_MS = 400.0
TROUGH_MS = 1.0
PEAK_MS = 1.8


def spike_kernel(fs: float = FS, sign: int = 1, trough: float = 60.0, peak=20.0):
    t = np.arange(int(4e-3 * fs)) / fs * 1000
    kernel = -trough * np.exp(-0.5 * ((t - TROUGH_MS) / 0.3) ** 2) + peak * np.exp(
        -0.5 * ((t - PEAK_MS) / 0.5) ** 2
    )
    return sign * kernel


# Noiseless reference features of the kernel (the positive lobe shifts the extrema).
_REF = spike_kernel()
REF_WIDTH_MS = (_REF.argmax() - _REF.argmin()) / (FS / 1000)  # 0.95 ms
REF_MIN, REF_MAX = _REF.min(), _REF.max()  # -54.5 pA, 18.9 pA


def onsets(fs: float = FS) -> list[int]:
    step = int(SPACING_MS * fs / 1000)
    return list(range(step // 2, int(DURATION_S * fs) - step // 2, step))


def spike_trace(
    fs: float = FS, offset: float = 0.0, seed: int = 0, kernel=None, starts=None
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 2.0, int(DURATION_S * fs)) + offset
    kernel = spike_kernel(fs) if kernel is None else kernel
    for onset in onsets(fs) if starts is None else starts:
        y[onset : onset + kernel.size] += kernel[: y.size - onset]
    return y


def expected_troughs(fs: float = FS) -> np.ndarray:
    return np.array(onsets(fs)) + int(TROUGH_MS * fs / 1000)


def make_acq(array: np.ndarray, acq_number: int = 1, fs: float = FS):
    return AcquisitionData(
        acq_number=acq_number,
        array=array,
        epoch=0,
        name=f"spikes_{acq_number}",
        pulse_pattern=0,
        rc_amp=0.0,
        rc_check_pulse_end_index=0,
        rc_check_pulse_start_index=0,
        _fs=fs,
        time_stamp=0.0,
        pulse_segments=[],
        units="pA",
    )


def analyzed(array: np.ndarray, **config) -> SpontaneousSpikeAcquisition:
    acq = SpontaneousSpikeAcquisition(acq_data=make_acq(array))
    acq.analyze(SpontaneousSpikeAcquisitionConfig(**config))
    return acq


# ---------------------------------------------------------------------------
# Registry and config
# ---------------------------------------------------------------------------


def test_registry_and_keys():
    assert SpontaneousSpikeAcquisition.analysis_key() == "spontaneous_spikes"
    assert SpontaneousSpikeAcquisitionConfig.analysis_key() == "spontaneous_spikes"
    assert SpontaneousSpikeConfig.analysis_key() == "spontaneous_spikes"
    assert SpontaneousSpikeEpoch.analysis_key() == "spontaneous_spikes"
    assert AnalysisRegistry.get_epoch("spontaneous_spikes") is SpontaneousSpikeEpoch


def test_config_fields_match_find_spikes():
    # ``analyze`` forwards the config as keyword arguments.
    peaks, _ = find_spikes(
        spike_trace(), FS, **vars(SpontaneousSpikeAcquisitionConfig())
    )
    assert peaks.size == len(onsets())


# ---------------------------------------------------------------------------
# find_spikes
# ---------------------------------------------------------------------------


def test_find_spikes_locates_every_trough():
    peaks, waveforms = find_spikes(spike_trace(), FS)

    np.testing.assert_allclose(peaks, expected_troughs(), atol=2)
    # 2 ms before and 3 ms after the trough.
    assert waveforms.shape == (len(onsets()), int(5 * FS / 1000))
    assert np.all(np.argmin(waveforms, axis=1) == pytest.approx(40, abs=2))


@pytest.mark.parametrize("offset", [0.0, -100.0, -300.0, 100.0])
def test_find_spikes_ignores_the_holding_current(offset):
    reference, _ = find_spikes(spike_trace(), FS)
    peaks, _ = find_spikes(spike_trace(offset=offset), FS)

    np.testing.assert_array_equal(peaks, reference)


@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_find_spikes_amplitude_gate_holds_at_any_offset(offset):
    # Peak-to-peak ~75 pA; threshold * MAD ~9.5 pA. The gate is prominence times
    # that: ~57 pA at 6 (kept), ~95 pA at 10 (rejected). Before C8h a positive
    # offset made the gate negative, so nothing was ever rejected.
    trace = spike_trace(offset=offset)

    assert find_spikes(trace, FS, prominence=6.0)[0].size == len(onsets())
    assert find_spikes(trace, FS, prominence=10.0)[0].size == 0


@pytest.mark.parametrize("fs", [10000.0, 20000.0, 50000.0])
def test_min_width_is_in_ms(fs):
    peaks, _ = find_spikes(spike_trace(fs=fs), fs)
    np.testing.assert_allclose(peaks, expected_troughs(fs), atol=fs / 10000)

    # The trough is ~0.7 ms wide at half prominence.
    assert find_spikes(spike_trace(fs=fs), fs, min_width=1.0)[0].size == 0


def test_find_spikes_on_noise_returns_empty_arrays():
    peaks, waveforms = find_spikes(np.random.default_rng(3).normal(0, 2, 100000), FS)

    assert peaks.shape == (0,) and waveforms.shape == (0,)


def test_find_spikes_rejects_positive_first_waveforms():
    # Inverted spike: its trough is preceded by the larger positive peak.
    trace = spike_trace(kernel=spike_kernel(sign=-1))

    assert find_spikes(trace, FS)[0].size == 0


def test_find_spikes_skips_spikes_without_a_full_window():
    n = int(DURATION_S * FS)
    # Troughs 1 ms from the start and 2.5 ms from the end: windows need 2 and 3 ms.
    trace = spike_trace(starts=[0, n - 70, 40000])
    peaks, _ = find_spikes(trace, FS)

    np.testing.assert_allclose(peaks, [40020], atol=2)


# ---------------------------------------------------------------------------
# presence, modulation_index, waveform_features
# ---------------------------------------------------------------------------


def test_presence_uniform_firing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = presence(np.arange(5.0, 1000.0, 10.0), 0, 1000)

    assert out.presence_ratio == 1.0
    assert out.reg_slope == pytest.approx(0.0)
    assert out.modulation_index == pytest.approx(0.0, abs=1e-12)
    # Constant counts: linregress has no p-value.
    assert np.isnan(out.reg_pvalue)


def test_presence_single_burst_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = presence(np.array([10.0, 20.0, 30.0]), 0, 1000)

    assert out.presence_ratio == pytest.approx(0.1)
    assert out.modulation_index == pytest.approx(1.0)


def test_presence_window_defaults_to_the_spike_range():
    out = presence(np.arange(0.0, 100.0, 10.0))

    assert out.presence_ratio == 1.0


def test_presence_trend():
    # Counts grow by one spike per bin.
    times = np.concatenate([np.full(i, i * 10.0 + 5.0) for i in range(1, 11)])
    out = presence(times, 0, 100)

    assert out.reg_slope == pytest.approx(1.0)
    assert out.reg_pvalue < 1e-6


@pytest.mark.parametrize(
    ("times", "nbins"), [(np.array([]), 10), (np.array([1.0, 2.0, 3.0]), 2)]
)
def test_presence_nan_cases(times, nbins):
    out = presence(times, 0, 10, nbins=nbins)

    assert all(np.isnan(v) for v in vars(out).values())


def test_modulation_index_of_no_spikes_is_nan():
    assert np.isnan(modulation_index(np.zeros(5)))


def test_waveform_features():
    waveforms = np.array([[0.0, -5.0, 0.0, 3.0, 0.0], [0.0, 0.0, -8.0, 0.0, 6.0]])
    out = waveform_features(waveforms)

    np.testing.assert_array_equal(out.minimum_pa, [-5.0, -8.0])
    np.testing.assert_array_equal(out.maximum_pa, [3.0, 6.0])
    np.testing.assert_array_equal(out.maximum_index, [3, 4])
    np.testing.assert_array_equal(out.width_index, [2, 2])


# ---------------------------------------------------------------------------
# SpontaneousSpikeAcquisition
# ---------------------------------------------------------------------------


def test_analyze_without_config_uses_defaults():
    acq = SpontaneousSpikeAcquisition(acq_data=make_acq(spike_trace()))
    acq.analyze(None)

    np.testing.assert_array_equal(acq["spike_index"], find_spikes(spike_trace(), FS)[0])


def test_data_requires_analysis():
    acq = SpontaneousSpikeAcquisition(acq_data=make_acq(spike_trace()))
    with pytest.raises(ValueError, match="Run analysis first"):
        acq.data()


def test_data_acquisition_summary():
    acq_data, spk_data = analyzed(spike_trace(), threshold=7.0).data()
    n = len(onsets())

    assert acq_data["acq_number"] == 1
    assert acq_data["n_spikes"] == n
    assert acq_data["frequency_hz"] == pytest.approx(n / DURATION_S)
    assert acq_data["iei_ms"] == pytest.approx(SPACING_MS, abs=0.2)
    assert acq_data["exp(log(iei_ms))"] == pytest.approx(SPACING_MS, abs=0.2)
    assert acq_data["cv"] < 1e-3
    assert acq_data["divisor_sfa"] == pytest.approx(1.0, abs=1e-3)
    assert acq_data["presence_ratio"] == 1.0
    assert acq_data["modulation_index"] < 0.05
    # Trough to positive peak.
    assert acq_data["width_ms"] == pytest.approx(REF_WIDTH_MS, abs=0.15)
    assert acq_data["minimum_pa"] == pytest.approx(REF_MIN, abs=3)
    assert acq_data["maximum_pa"] == pytest.approx(REF_MAX, abs=3)
    # Peak time from the window start (2 ms before the trough).
    assert acq_data["maximum_ms"] == pytest.approx(2.0 + REF_WIDTH_MS, abs=0.15)

    assert "waveforms" not in spk_data
    assert set(spk_data) == {
        "spike_ms",
        "maximum_ms",
        "minimum_pa",
        "maximum_pa",
        "width_ms",
        "acq_number",
    }
    np.testing.assert_allclose(
        spk_data["spike_ms"], expected_troughs() / (FS / 1000), atol=0.1
    )
    np.testing.assert_array_equal(spk_data["acq_number"], np.ones(n))


def test_data_output_type_samples():
    acq = analyzed(spike_trace())
    acq_ms, spk_ms = acq.data()
    acq_s, spk_s = acq.data(output_type="samples")
    scale = FS / 1000

    assert acq_s["iei_samples"] == pytest.approx(acq_ms["iei_ms"] * scale)
    assert acq_s["width_samples"] == pytest.approx(acq_ms["width_ms"] * scale)
    np.testing.assert_array_equal(spk_s["spike_samples"], acq["spike_index"])
    # Presence bins the recording in the same unit as the spike times.
    for key in ["presence_ratio", "reg_slope", "modulation_index"]:
        assert acq_s[key] == pytest.approx(acq_ms[key])
    # Unit-free values do not depend on the output type.
    assert acq_s["cv"] == pytest.approx(acq_ms["cv"])
    assert acq_s["frequency_hz"] == acq_ms["frequency_hz"]


def test_data_format_keys():
    acq_data, spk_data = analyzed(spike_trace()).data(format_keys=True)

    for key in [
        "Acq Number",
        "Frequency (Hz)",
        "N Spikes",
        "IEI (ms)",
        "exp(log(IEI (ms)))",
        "CV",
        "Presence Ratio",
        "Width (ms)",
        "Minimum (pA)",
    ]:
        assert key in acq_data
    assert set(spk_data) == {
        "Spike (ms)",
        "Maximum (ms)",
        "Minimum (pA)",
        "Maximum (pA)",
        "Width (ms)",
        "Acq Number",
    }


def test_no_spikes_gives_zero_frequency_without_warnings():
    acq = analyzed(np.random.default_rng(3).normal(0, 2, int(DURATION_S * FS)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        acq_data, spk_data = acq.data()

    assert acq_data["n_spikes"] == 0
    assert acq_data["frequency_hz"] == 0.0
    for key in ["iei_ms", "cv", "presence_ratio", "modulation_index"]:
        assert np.isnan(acq_data[key])
    assert "width_ms" not in acq_data
    assert spk_data["spike_ms"].size == 0 and spk_data["acq_number"].size == 0


def test_reanalysis_drops_stale_features():
    acq = analyzed(spike_trace())
    acq.analyze(SpontaneousSpikeAcquisitionConfig(threshold=1000.0))
    acq_data, spk_data = acq.data()

    assert acq_data["n_spikes"] == 0
    assert "width_ms" not in acq_data and "width_ms" not in spk_data


def test_waveforms_and_acquisition_plot_helpers():
    acq = analyzed(spike_trace())
    x, y = acq.waveforms()

    assert y.shape == (len(onsets()), x.size)
    np.testing.assert_allclose(x, np.arange(100) / (FS / 1000))
    x_acq, y_acq = acq.acquisition()
    assert x_acq[-1] == pytest.approx(DURATION_S * 1000 - 1 / (FS / 1000))

    empty = analyzed(np.zeros(int(DURATION_S * FS)))
    x, y = empty.waveforms()
    assert x.size == 0 and y.size == 0


# ---------------------------------------------------------------------------
# SpontaneousSpikeEpoch
# ---------------------------------------------------------------------------


def run_epoch(arrays: dict[int, np.ndarray]) -> SpontaneousSpikeEpoch:
    epoch = SpontaneousSpikeEpoch()
    epoch.load_acquisitions(4, {k: make_acq(v, k) for k, v in arrays.items()})
    epoch.analyze()
    epoch.features()
    return epoch


def test_epoch_tables():
    epoch = run_epoch({1: spike_trace(seed=0), 2: spike_trace(seed=1)})
    acqs = epoch.df_dict["Acq Parameters"]
    spikes = epoch.df_dict["Spike Parameters"]

    assert epoch.epoch_id == 4
    assert list(acqs["Acq Number"]) == [1, 2]
    assert list(acqs["N Spikes"]) == [len(onsets())] * 2
    assert len(spikes) == 2 * len(onsets())
    assert list(spikes.index) == list(range(len(spikes)))
    assert sorted(spikes["Acq Number"].unique()) == [1, 2]
    assert "Waveforms" not in spikes.columns
    assert spikes["Width (ms)"].mean() == pytest.approx(REF_WIDTH_MS, abs=0.15)


def test_epoch_with_an_empty_acquisition():
    epoch = run_epoch({1: spike_trace(), 2: np.zeros(int(DURATION_S * FS))})
    acqs = epoch.df_dict["Acq Parameters"]
    spikes = epoch.df_dict["Spike Parameters"]

    assert list(acqs["N Spikes"]) == [len(onsets()), 0]
    assert len(spikes) == len(onsets())
    assert set(spikes["Acq Number"]) == {1}


def test_epoch_without_acquisitions():
    epoch = run_epoch({})

    assert epoch.df_dict["Acq Parameters"].empty
    assert isinstance(epoch.df_dict["Spike Parameters"], pd.DataFrame)
    assert epoch.df_dict["Spike Parameters"].empty
