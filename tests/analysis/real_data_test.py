"""Analyses on the GIN recordings (CHUNK-9; marker ``network``).

Current clamp is compared with the results the old ClampSuite (0.0.5) saved for
the same 56 recordings. There are no old results for the mEPSC set, so those
tests check the screening criteria, the event direction and the event counts.

``lfp`` is registered but not implemented yet. The olfp recordings therefore test
the functions that class will be built from.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from clampsuite.analysis.current_clamp.acq import CurrentClampAcquisitionConfig
from clampsuite.analysis.current_clamp.epoch import CurrentClampConfig
from clampsuite.analysis.evoked.epoch import EvokedPSCConfig
from clampsuite.analysis.postsynaptic.acq import PostSynapticAcquisitionConfig
from clampsuite.analysis.postsynaptic.epoch import PostSynapticConfig
from clampsuite.functions.evoked_psc import EvokedPSC, iterative_peak_window
from clampsuite.functions.lfp import evoked
from clampsuite.loader import AcquisitionData, ScanImageLoader
from clampsuite.manager import ExpManager
from clampsuite.preprocess.detrend import Mean
from clampsuite.preprocess.filter import FIRFilter

LFP_LOWPASS = FIRFilter(order=301, low_pass=300, low_width=100)
PSC_LOWPASS = FIRFilter(order=301, low_pass=600, low_width=300)


def analyze(files, config, preprocessor=None) -> dict[int, dict[str, pd.DataFrame]]:
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(files)
    if preprocessor is not None:
        exp.add_preprocessor(preprocessor)
    exp.add_analyses([config])
    assert exp.analyze()
    return exp.get_all_data()[config.analysis_key()]


def load(files, preprocessor) -> list[AcquisitionData]:
    epochs = ScanImageLoader(callback_func=lambda x: None).load_files(files)
    acqs = [acq for epoch in epochs.values() for acq in epoch.values()]
    for acq in acqs:
        acq.add_preprocessor(preprocessor)
    return acqs


# --- Current clamp ----------------------------------------------------------


@pytest.fixture(scope="module")
def current_clamp_tables(msn_current_clamp_experiment):
    """New results with the settings of the old analysis (its YAML on GIN)."""
    files, _ = msn_current_clamp_experiment
    config = CurrentClampAcquisitionConfig(
        min_spike_voltage=-15, threshold_method="third_derivative"
    )
    return analyze(files, CurrentClampConfig(acquisition_config=config))


def by_acquisition(tables) -> pd.DataFrame:
    acqs = pd.concat([t["Acq Parameters"] for t in tables.values()])
    spikes = pd.concat([t["Spike Parameters"] for t in tables.values()])
    acqs = acqs.set_index("Acq Number").sort_index()
    counts = spikes.groupby("Acq Number").size()
    acqs["Spikes"] = counts.reindex(acqs.index, fill_value=0)
    return acqs


@pytest.fixture(scope="module")
def old_and_new(msn_current_clamp_experiment, current_clamp_tables):
    _, xlsx = msn_current_clamp_experiment
    old = pd.read_excel(xlsx, sheet_name="Raw data").set_index("Acquisition")
    old = old.sort_index()
    new = by_acquisition(current_clamp_tables)
    assert list(old.index) == list(new.index) == list(range(1, 57))
    return old, new


def test_current_clamp_epochs_and_pulses_match_old_results(old_and_new):
    old, new = old_and_new
    assert new["Epoch"].tolist() == old["Epoch"].tolist()
    np.testing.assert_allclose(new["Pulse Amp (pA)"], old["Pulse amp (pA)"])


def test_current_clamp_spike_counts_match_old_results(old_and_new):
    old, new = old_and_new
    assert new["Spikes"].tolist() == old["Num spikes"].fillna(0).tolist()
    assert (new["Spikes"] > 0).sum() == 25
    # Ramp rates differ (21-23 vs 8-9 Hz), so only step sweeps are compared.
    steps = old["Ramp"] == 0
    np.testing.assert_allclose(
        new.loc[steps, "Freq (Hz)"], old.loc[steps, "Hertz"].fillna(0)
    )


def test_current_clamp_first_spikes_match_old_results(old_and_new):
    old, new = old_and_new
    spiking = new["Spikes"] > 0
    old, new = old[spiking], new[spiking]
    np.testing.assert_allclose(new["Peak (mV)"], old["Spike peak volt (mV)"])
    np.testing.assert_allclose(new["HW (ms)"], old["Spike width (ms)"], atol=0.05)
    # Thresholds are close, not equal; on the slow ramps they differ more.
    steps = old["Ramp"] == 0
    np.testing.assert_allclose(
        new.loc[steps, "Threshold (mV)"],
        old.loc[steps, "Spike threshold (mV)"],
        rtol=0,
        atol=1.5,
    )


def test_current_clamp_passive_properties_match_old_results(
    old_and_new, current_clamp_tables, msn_current_clamp_experiment
):
    """Baseline and delta V are close to the old values, not equal."""
    old, new = old_and_new
    np.testing.assert_allclose(
        new["Baseline (mV)"], old["Baseline mean (pA)"], rtol=0, atol=1.5
    )
    passive = old["Pulse amp (pA)"] <= 0
    np.testing.assert_allclose(
        new.loc[passive, "Delta V (mV)"],
        old.loc[passive, "Delta V (mV)"],
        rtol=0,
        atol=1,
    )
    _, xlsx = msn_current_clamp_experiment
    old_epoch = pd.read_excel(xlsx, sheet_name="Final data (pulse)").iloc[0]
    epoch = current_clamp_tables[1]["Epoch Parameters"].iloc[0]
    assert epoch["Rheobase (pA)"] == old_epoch["Rheobase (pA)"] == 187.5


def test_ramp_rheobase_matches_old_results(old_and_new, msn_current_clamp_experiment):
    files, _ = msn_current_clamp_experiment
    old, _ = old_and_new
    tables = analyze(files[52:], CurrentClampConfig())
    row = tables[2]["Epoch Parameters"].iloc[0]
    # Thresholds may move by a few samples (1 ms is 0.08 pA).
    expected = old["Ramp rheobase (pA)"].loc[53:56].mean()
    assert row["Rheobase (pA)"] == pytest.approx(expected, abs=0.2)
    assert row[["FI Max Value", "FI Midpoint", "FI Slope", "FI Offset"]].isna().all()


def test_current_clamp_default_settings_find_the_same_spikes(
    msn_current_clamp_experiment, old_and_new
):
    files, _ = msn_current_clamp_experiment
    new = by_acquisition(analyze(files, CurrentClampConfig()))
    old, _ = old_and_new
    assert new["Spikes"].tolist() == old["Num spikes"].fillna(0).tolist()
    spiking = new[new["Spikes"] > 0]
    assert (spiking["Threshold (ms)"] < spiking["Peak (ms)"]).all()
    assert spiking["Threshold (mV)"].between(-45, -20).all()


# --- mEPSCs -----------------------------------------------------------------


def test_mepsc_analysis(msn_mepsc_data_scanimage):
    config = PostSynapticConfig()
    tables = analyze(msn_mepsc_data_scanimage, config, PSC_LOWPASS)
    assert list(tables) == [4]
    events, acqs = tables[4]["Event Parameters"], tables[4]["Acq Parameters"]

    criteria = config.acquisition_config
    assert (events["Amplitude (pA)"] >= criteria.amp_threshold).all()
    assert (
        events["Rise Time (ms)"]
        .between(criteria.min_rise_time, criteria.max_rise_time)
        .all()
    )
    assert (events["Est Tau (ms)"] >= criteria.min_decay_time).all()

    counts = events.groupby("Acq Number").size()
    assert list(counts.index) == [61, 62, 63, 64, 65]
    # Not hand-checked: guards against changes in detection. A borderline event
    # may differ between platforms.
    np.testing.assert_allclose(counts, [37, 31, 26, 32, 36], rtol=0, atol=2)
    # The 101000 samples before the RC check.
    np.testing.assert_allclose(acqs["Acq Length (s)"], 10.1)
    np.testing.assert_allclose(acqs["Freq (Hz)"], counts / 10.1)


def test_mepscs_are_inward(msn_mepsc_data_scanimage):
    counts = {}
    for invert in (False, True):
        config = PostSynapticConfig(
            acquisition_config=PostSynapticAcquisitionConfig(invert=invert)
        )
        tables = analyze(msn_mepsc_data_scanimage, config, PSC_LOWPASS)
        counts[invert] = len(tables[4]["Event Parameters"])
    assert counts[False] > 5 * counts[True]


# --- Evoked responses -------------------------------------------------------


def test_oepsc_peaks(oepsc_data_scanimage):
    """Acquisitions 1-5 are inward currents, 6-10 outward ones."""
    acqs = load(oepsc_data_scanimage, PSC_LOWPASS)
    assert [acq.acq_number for acq in acqs] == list(range(1, 11))
    for acq in acqs:
        (event,) = iterative_peak_window(
            acq.acquisition,
            window_offset=3,
            window_size=150,
            pulse_starts=np.array([acq.pulse_segments[1].start]),
            sample_rate=acq.fs,
            statistic="max",
        )
        baseline = acq.acquisition[9000:10000].mean()
        if acq.acq_number <= 5:
            assert event["peak_y"] < baseline
            assert 1008 < event["peak_x"] < 1014
            assert 550 < event["amplitude"] < 620
        else:
            assert event["peak_y"] > baseline
            assert 1025 < event["peak_x"] < 1070
            assert 600 < event["amplitude"] < 780


def test_paired_pulse_depression_recovers(paired_pulse_data_scanimage):
    """The second response is smaller, and less so after 200 ms than 100 ms."""
    ratios: dict[float, list[float]] = {100.0: [], 200.0: []}
    for acq in load(paired_pulse_data_scanimage, PSC_LOWPASS):
        starts = [s.start for s in acq.pulse_segments if s.amp > 0]
        first, second = iterative_peak_window(
            acq.acquisition,
            window_offset=3,
            window_size=40,
            pulse_starts=np.array(starts),
            sample_rate=acq.fs,
            statistic="max",
        )
        for event, start in zip((first, second), starts, strict=True):
            assert 10 < event["peak_x"] - start < 16
        ratios[starts[1] - starts[0]].append(second["amplitude"] / first["amplitude"])
    assert [len(i) for i in ratios.values()] == [5, 5]
    assert max(ratios[100.0]) < min(ratios[200.0])
    assert max(ratios[200.0]) < 1


def test_evoked_psc_epoch_with_both_directions(oepsc_data_scanimage):
    tables = analyze(oepsc_data_scanimage, EvokedPSCConfig(), PSC_LOWPASS)[1]
    pulses = tables["Pulse Parameters"].set_index("Acq Number")
    assert (pulses["Direction"].loc[:5] == "negative").all()
    assert (pulses["Direction"].loc[6:] == "positive").all()
    assert not pulses["Failure"].any()
    assert pulses["Latency (ms)"].between(3, 7).all()
    # The inward decays have a slow component that one exponential misses.
    assert (pulses["Decay r2"] > 0.88).all()
    epoch = tables["Epoch Parameters"].set_index("Direction")
    assert epoch["Acquisitions"].tolist() == [5, 5]
    assert epoch.loc["negative", "Amplitude (pA)"] == pytest.approx(590, abs=15)
    assert epoch.loc["positive", "Amplitude (pA)"] == pytest.approx(688, abs=15)
    # The outward currents (NMDA) decay much more slowly.
    assert epoch.loc["negative", "Est Tau (ms)"] == pytest.approx(13.5, abs=1.5)
    assert epoch.loc["positive", "Est Tau (ms)"] == pytest.approx(542, abs=30)


def test_evoked_psc_paired_pulse_ratio(paired_pulse_data_scanimage):
    tables = analyze(paired_pulse_data_scanimage, EvokedPSCConfig(), PSC_LOWPASS)
    ratios = {}
    for table in tables.values():
        second = table["Epoch Parameters"].set_index("Pulse").loc[2]
        ratios[second["Time After First Pulse (ms)"]] = second["Amplitude Ratio"]
        assert 5 < second["Tail (pA)"] < 30
    assert ratios == pytest.approx({100: 0.43, 200: 0.59}, abs=0.03)


@pytest.mark.parametrize("isi", [20, 33])
def test_evoked_psc_tail_follows_a_real_decay(oepsc_data_scanimage, isi):
    """A pulse that never happened: the tail must follow the measured decay better
    than the level just before the pulse does.
    """
    errors = []
    for acq in load(oepsc_data_scanimage, PSC_LOWPASS)[:5]:
        trace = acq.acquisition
        analysis = EvokedPSC(trace, acq.fs, [1000, 1000 + isi])
        analysis.analyze()
        pulse = 10000 + isi * 10
        after = slice(pulse + 20, pulse + 300)
        level = trace[pulse - 20 : pulse].mean()
        errors.append(
            [
                np.sqrt(np.mean((t - trace[after]) ** 2))
                for t in (analysis.tail()[after], level)
            ]
        )
    tail, local = np.mean(errors, axis=0)
    assert tail < 0.6 * local


def test_olfp_field_potential(olfp_data_scanimage):
    acqs = load(olfp_data_scanimage, [Mean(850, 950), LFP_LOWPASS])
    assert len(acqs) == 10
    for acq in acqs:
        host = SimpleNamespace(
            filtered_array=acq.acquisition,
            _pulse_start=acq.pulse_start_index,
            s_r_c=acq.s_r_c,
        )
        host.fiber_volley_sec = lambda host=host: evoked.fiber_volley_sec(host)
        evoked.field_potential(host)
        evoked.find_fiber_volley(host)
        evoked.find_slope_start(host)
        evoked.find_slope_array(host)

        latency = (host._fp_x - host._pulse_start) / acq.s_r_c
        assert 8 < latency < 13
        assert -0.07 < host.fp_y < -0.045
        # The fiber volley comes first and is smaller.
        assert host._pulse_start < host._fv_x < host.max_x < host._fp_x
        assert host.fp_y < host.fv_y < 0
        slope = np.polyfit(host._slope_x / acq.s_r_c, host.slope_y, 1)[0]
        assert slope < 0
