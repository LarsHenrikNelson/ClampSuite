"""ExpManager tests (CHUNK-4).

Covers the orchestration-tier contract after the BUG-05/BUG-06 fixes:
loader auto-detection by suffix, preprocessor application, and the
``analyze()`` -> ``get_all_data()`` end-to-end flow with synthetic step
and ramp sweeps for the current_clamp and chirp analyses.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from clampsuite.analysis.chirp.acq import ChirpAcquisitionConfig
from clampsuite.analysis.chirp.epoch import ChirpConfig
from clampsuite.analysis.current_clamp.acq import CurrentClampAcquisitionConfig
from clampsuite.analysis.current_clamp.epoch import (
    CurrentClampConfig,
    CurrentClampEpoch,
)
from clampsuite.analysis.postsynaptic.acq import (
    PostSynapticAcquisition,
    PostSynapticAcquisitionConfig,
)
from clampsuite.analysis.postsynaptic.epoch import PostSynapticConfig
from clampsuite.analysis.ramp.epoch import RampConfig
from clampsuite.loader import (
    ABFLoader,
    AcquisitionData,
    JSONLoader,
    PulseSegment,
    ScanImageLoader,
)
from clampsuite.manager import ExpManager
from clampsuite.preprocess.detrend import Mean
from clampsuite.preprocess.filter import NoFilter

DATA_DIR = Path(__file__).resolve().parents[0] / "data" / "abf"
ABF_FILE = DATA_DIR / "2026_04_08_0002.abf"
ABF_FILES = [ABF_FILE, DATA_DIR / "2026_04_08_0003.abf"]

FS = 10000.0
N_SAMPLES = 10000
PULSE_START_MS = 100.0
PULSE_END_MS = 500.0
BASELINE_MV = -70.0


# ---------------------------------------------------------------------------
# Synthetic sweep builders (deterministic, offline)
# ---------------------------------------------------------------------------


def _segments(
    pulse_amp: float, seg_type: Literal["step", "ramp", "other"] = "step"
) -> list[PulseSegment]:
    return [
        PulseSegment(0.0, PULSE_START_MS, 0.0),
        PulseSegment(
            PULSE_START_MS, PULSE_END_MS - PULSE_START_MS, pulse_amp, seg_type
        ),
        PulseSegment(PULSE_END_MS, 1000.0 - PULSE_END_MS, 0.0),
    ]


def _time_ms() -> np.ndarray:
    return np.arange(N_SAMPLES) / FS * 1000.0


def _pulse_response(
    steady_state: float,
    sag_amp: float = 0.0,
    tau_charge: float = 5.0,
    tau_release: float = 10.0,
) -> np.ndarray:
    """Exponential charge to ``steady_state`` during the pulse, sag-like
    early deflection via ``sag_amp`` and exponential release afterwards."""
    t = _time_ms()
    array = np.full(N_SAMPLES, BASELINE_MV, dtype=float)
    in_pulse = (t >= PULSE_START_MS) & (t < PULSE_END_MS)
    t_in = t[in_pulse] - PULSE_START_MS
    array[in_pulse] = (
        BASELINE_MV
        + (steady_state - BASELINE_MV) * (1 - np.exp(-t_in / tau_charge))
        + sag_amp * np.exp(-t_in / 50.0)
    )
    after = t >= PULSE_END_MS
    t_after = t[after] - PULSE_END_MS
    array[after] = steady_state + (BASELINE_MV - steady_state) * (
        1 - np.exp(-t_after / tau_release)
    )
    return array


def _add_spike(array: np.ndarray, peak_index: int, plateau: float) -> None:
    """Superimpose a deterministic spike (rise, fall, AHP, recovery)."""
    peak_mv = BASELINE_MV + 100.0
    ahp_mv = plateau - 5.0
    rise = np.linspace(plateau, peak_mv, 21)
    array[peak_index - 20 : peak_index + 1] = rise
    fall = np.linspace(peak_mv, ahp_mv, 30)
    array[peak_index + 1 : peak_index + 31] = fall
    recover_t = np.arange(1, 101)
    array[peak_index + 31 : peak_index + 131] = ahp_mv + (plateau - ahp_mv) * (
        1 - np.exp(-recover_t / 20.0)
    )


def make_acq(
    acq_number: int,
    pulse_amp: float,
    array: np.ndarray,
    seg_type: Literal["step", "ramp", "other"] = "step",
    epoch: int = 0,
) -> AcquisitionData:
    return AcquisitionData(
        acq_number=acq_number,
        array=array,
        epoch=epoch,
        name=f"synthetic_{acq_number:03d}",
        pulse_pattern=0,
        rc_amp=0.0,
        rc_check_pulse_end_index=N_SAMPLES,
        rc_check_pulse_start_index=N_SAMPLES,
        _fs=FS,
        time_stamp=0.0,
        pulse_segments=_segments(pulse_amp, seg_type),
        acq_type=seg_type,
        units="mV",
    )


def spike_trace(pulse_amp: float, spike_indices: list[int]) -> np.ndarray:
    plateau = BASELINE_MV + pulse_amp * 0.05
    array = _pulse_response(plateau)
    for peak_index in spike_indices:
        _add_spike(array, peak_index, plateau)
    return array


def ramp_trace(rise_mv: float = 15.0) -> np.ndarray:
    """Linear voltage ramp during the pulse window."""
    t = _time_ms()
    array = np.full(N_SAMPLES, BASELINE_MV, dtype=float)
    in_pulse = (t >= PULSE_START_MS) & (t < PULSE_END_MS)
    t_in = t[in_pulse] - PULSE_START_MS
    array[in_pulse] = BASELINE_MV + rise_mv * t_in / (PULSE_END_MS - PULSE_START_MS)
    after = t >= PULSE_END_MS
    t_after = t[after] - PULSE_END_MS
    peak = BASELINE_MV + rise_mv
    array[after] = peak + (BASELINE_MV - peak) * (1 - np.exp(-t_after / 10.0))
    return array


def make_epoch_acqs(epoch: int, first_acq_number: int) -> dict[int, AcquisitionData]:
    """One epoch: subthreshold step, spiking step, hyperpolarizing step
    (with sag) and a ramp sweep."""
    spike_indices = [2000, 3000, 4000]
    spiking_amp = 150.0 if epoch == 0 else 250.0
    acqs = [
        make_acq(
            first_acq_number,
            20.0,
            _pulse_response(BASELINE_MV + 2.0),
            epoch=epoch,
        ),
        make_acq(
            first_acq_number + 1,
            spiking_amp,
            spike_trace(spiking_amp, spike_indices),
            epoch=epoch,
        ),
        make_acq(
            first_acq_number + 2,
            -50.0 if epoch == 0 else -100.0,
            _pulse_response(BASELINE_MV - 8.0, sag_amp=-4.0),
            epoch=epoch,
        ),
        make_acq(
            first_acq_number + 3,
            150.0 if epoch == 0 else 200.0,
            ramp_trace(),
            seg_type="ramp",
            epoch=epoch,
        ),
    ]
    return {acq.acq_number: acq for acq in acqs}


def chirp_stimulus(n_acqs: int) -> np.ndarray:
    """Deterministic 1 -> 500 Hz sine sweep, one column per acquisition."""
    t_s = np.arange(N_SAMPLES) / FS
    wave = 10.0 * np.sin(2 * np.pi * (1.0 * t_s + (500.0 - 1.0) / 2.0 * t_s**2))
    return np.tile(wave[:, None], (1, n_acqs))


def test_load_acqs_autodetects_abf_loader():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(ABF_FILE)
    assert isinstance(exp.loader, ABFLoader)
    assert len(exp.epochs) > 0
    assert isinstance(exp.epochs[next(iter(exp.epochs))], dict)


def test_load_acqs_accepts_str_path():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(str(ABF_FILE))
    assert isinstance(exp.loader, ABFLoader)


def test_load_acqs_autodetects_mat_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(ScanImageLoader, "load_files", lambda self, paths: {})
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(tmp_path / "AD0.mat")
    assert isinstance(exp.loader, ScanImageLoader)
    assert exp.epochs == {}


def test_load_acqs_autodetects_json_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(JSONLoader, "load_files", lambda self, paths: {})
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(tmp_path / "exp.json")
    assert isinstance(exp.loader, JSONLoader)
    assert exp.epochs == {}


def test_load_acqs_reuses_first_loader(monkeypatch, tmp_path):
    """The loader is chosen from the first suffix and then reused."""
    monkeypatch.setattr(JSONLoader, "load_files", lambda self, paths: {})
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(tmp_path / "exp.json")
    exp.load_acqs(ABF_FILE)
    assert isinstance(exp.loader, JSONLoader)


def test_load_acqs_multiple_abf_files():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(ABF_FILES)
    assert isinstance(exp.loader, ABFLoader)
    assert len(exp.epochs) >= 1
    names = [acq.name for acqs in exp.epochs.values() for acq in acqs.values()]
    for stem in {path.stem for path in ABF_FILES}:
        assert any(name.startswith(stem) for name in names)
    for acqs in exp.epochs.values():
        for acq in acqs.values():
            assert isinstance(acq, AcquisitionData)
            assert len(acq.pulse_segments) >= 2


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def test_add_preprocessor_applies_to_loaded_acqs():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(ABF_FILE)
    no_filter = NoFilter()
    mean = Mean()
    exp.add_preprocessor(no_filter)
    exp.add_preprocessor([mean])
    assert exp.preprocessing_params == [no_filter, mean]
    for acqs in exp.epochs.values():
        for acq in acqs.values():
            assert acq._preprocessors == [no_filter, mean]
            # Mean() detrends the processed data to a zero baseline.
            assert float(np.mean(acq.acquisition)) == pytest.approx(0.0, abs=1e-6)
            assert float(np.mean(acq.get_baseline())) == pytest.approx(
                float(np.mean(acq.array * acq.gain))
            )


def test_add_preprocessor_before_loading_records_only():
    exp = ExpManager()
    no_filter = NoFilter()
    exp.add_preprocessor(no_filter)
    assert exp.preprocessing_params == [no_filter]
    assert exp.epochs == {}


def test_load_acqs_unsupported_suffix_raises():
    exp = ExpManager()
    with pytest.raises(ValueError, match="not supported"):
        exp.load_acqs("not_a_real_file.nwb")


def test_add_analyses_extends_config():
    exp = ExpManager()
    exp.add_analyses([CurrentClampConfig()])
    exp.add_analyses([CurrentClampConfig(), CurrentClampConfig()])
    assert len(exp.analysis_config) == 3


def test_get_all_data_empty_returns_empty_dict():
    assert ExpManager().get_all_data() == {}


# ---------------------------------------------------------------------------
# analyze -> get_all_data end-to-end (synthetic step + ramp sweeps)
# ---------------------------------------------------------------------------


def test_analyze_and_get_all_data_current_clamp():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.epochs = {0: make_epoch_acqs(0, 1), 1: make_epoch_acqs(1, 5)}
    exp.add_analyses([CurrentClampConfig()])
    exp.analyze()

    # Contract: string keys (not config objects), one analyzer per epoch,
    # and the per-acquisition analysis actually ran.
    assert set(exp.analysis) == {"current_clamp"}
    analyzers = exp.analysis["current_clamp"]
    assert set(analyzers) == {0, 1}
    for epoch_id, analyzer in analyzers.items():
        assert analyzer.epoch_id == epoch_id
        assert len(analyzer._acquisitions) == 3  # the fourth is a ramp
        assert np.isfinite(analyzer._acquisitions[epoch_id * 4 + 2]["baseline_mv"])

    data = exp.get_all_data()
    assert set(data) == {"current_clamp"}
    for epoch_id, df_dict in data["current_clamp"].items():
        assert set(df_dict) == {
            "Spike Parameters",
            "Acq Parameters",
            "Epoch Parameters",
        }
        acq_df = df_dict["Acq Parameters"]
        assert len(acq_df) == 3
        assert acq_df["Freq (Hz)"].max() > 0
        assert np.isfinite(acq_df["Delta V (mV)"]).all()
        # The hyperpolarizing sweep produced a finite sag.
        sag_row = acq_df.loc[acq_df["Pulse Amp (pA)"].idxmin()]
        assert np.isfinite(sag_row["Sag (mV)"])
        # Epoch summary: rheobase is the first spiking sweep's amplitude.
        epoch_df = df_dict["Epoch Parameters"]
        expected_rheobase = 150.0 if epoch_id == 0 else 250.0
        assert epoch_df["Rheobase (pA)"].iloc[0] == pytest.approx(expected_rheobase)


def test_analyze_and_get_all_data_chirp():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.epochs = {0: make_epoch_acqs(0, 1)}
    config = ChirpConfig(
        acquisition_config=ChirpAcquisitionConfig(
            chirp=chirp_stimulus(4), f0=1.0, f1=500.0
        )
    )
    exp.add_analyses([config])
    exp.analyze()

    assert set(exp.analysis) == {"chirp"}
    analyzer = exp.analysis["chirp"][0]
    assert np.isfinite(analyzer._acquisitions[1]["impedance_MOhm"])

    data = exp.get_all_data()
    df_dict = data["chirp"][0]
    assert set(df_dict) == {
        "Acq Parameters",
        "Frequency",
        "Epoch Frequency",
        "Epoch Parameters",
    }
    acq_df = df_dict["Acq Parameters"]
    assert len(acq_df) == 4
    assert np.isfinite(acq_df["impedance_MOhm"]).all()
    assert (acq_df["q"] > 0).all()
    assert (acq_df["frequency_hz"] > 1.0).all() and (
        acq_df["frequency_hz"] < 500.0
    ).all()
    assert not df_dict["Frequency"].empty


def test_analyze_and_get_all_data_multiple_configs():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.epochs = {0: make_epoch_acqs(0, 1)}
    exp.add_analyses(
        [
            CurrentClampConfig(),
            ChirpConfig(
                acquisition_config=ChirpAcquisitionConfig(
                    chirp=chirp_stimulus(4), f0=1.0, f1=500.0
                )
            ),
        ]
    )
    exp.analyze()
    data = exp.get_all_data()
    assert set(data) == {"current_clamp", "chirp"}
    assert set(data["current_clamp"]) == {0}
    assert set(data["chirp"]) == {0}
    # Both analyses ran on the same loaded acquisitions; analyze() does not
    # consume or mutate the raw data.
    assert np.isclose(exp.epochs[0][1].array[0], BASELINE_MV)


# ---------------------------------------------------------------------------
# Legacy JSON curation -> ExpManager (C8k)
# ---------------------------------------------------------------------------

JSON_DIR = DATA_DIR.parent / "json" / "2024_03_20_8"
OLD_PEAK_MS = "Event time (ms)"


def curated_manager(files: list[Path]) -> ExpManager:
    """Manager holding the old GUI's filtered traces, with curation applied.

    The old 600 Hz remez filter is not in ClampSuite, and peaks are searched for
    again on the current trace. Using the saved filtered trace leaves the peak
    search as the only difference from the old results.
    """
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(files)
    for path in files:
        saved = JSONLoader.read_json(path)
        number = int(saved["acq_number"])
        acq = exp.epochs[int(saved["epoch"])][number]
        acq.array = np.asarray(saved["final_array"], dtype=float)
    exp.apply_curation()
    exp.add_analyses([PostSynapticConfig()])
    return exp


def test_curated_events_match_the_old_results():
    """AD0_343 is rejected in the YAML; AD0_344's 15 kept events have the peak
    times listed in the old results workbook."""
    files = sorted(JSON_DIR.glob("*.json"))
    exp = curated_manager(files)
    exp.analyze()
    tables = exp.get_all_data()["psc"][8]

    assert sorted(exp.epochs[8]) == [343, 344]
    assert list(tables["Acq Parameters"]["Acq Number"]) == [344]
    raw = pd.read_excel(JSON_DIR / "2024_03_20_8.xlsx", sheet_name="Raw data")
    old = np.sort(raw.loc[raw["Acquisition"] == 344, OLD_PEAK_MS].to_numpy(float))
    assert old.size == 15
    np.testing.assert_allclose(tables["Event Parameters"]["Peak (ms)"], old, atol=0.05)
    assert tables["Acq Parameters"]["Freq (Hz)"].iloc[0] == pytest.approx(15 / 10)


def test_curated_events_are_all_kept_on_the_raw_trace():
    """Peaks move on an unfiltered trace, but no kept event is lost."""
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs([JSON_DIR / "2024_03_20_8_AD0_344.json"])
    exp.apply_curation()
    exp.add_analyses([PostSynapticConfig()])
    exp.analyze()
    assert len(exp.get_all_data()["psc"][8]["Event Parameters"]) == 15


def test_epoch_with_only_rejected_acquisitions_is_skipped():
    exp = curated_manager([JSON_DIR / "2024_03_20_8_AD0_343.json"])
    exp.analyze()
    assert exp.get_all_data() == {"psc": {}}


def test_without_apply_curation_events_are_detected():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(sorted(JSON_DIR.glob("*.json")))
    exp.add_analyses([PostSynapticConfig()])
    exp.analyze()
    assert set(exp.analysis["psc"][8]._acquisitions) == {343, 344}


def test_rejected_acquisitions_are_skipped_in_every_analysis():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.epochs = {0: make_epoch_acqs(0, 1)}
    exp.rejected = {1}
    exp.add_analyses([CurrentClampConfig()])
    exp.analyze()
    assert set(exp.analysis["current_clamp"][0]._acquisitions) == {2, 3}


def test_apply_curation_needs_legacy_json():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(ABF_FILE)
    with pytest.raises(ValueError, match="legacy JSON"):
        exp.apply_curation()


def peak_misses(exp: ExpManager, epoch: int) -> tuple[int, dict[int, list[int]]]:
    """Count of kept events, and per acquisition the start positions of those
    whose peak is not the saved one."""
    assert isinstance(exp.loader, JSONLoader)
    total = 0
    misses = {}
    for number, acq in exp.analysis["psc"][epoch]._acquisitions.items():
        curation = exp.loader.curation[int(number)]
        assert isinstance(acq, PostSynapticAcquisition)
        assert curation.event_peaks is not None
        peaks = [int(event["peak_index"]) for event in acq._events]
        assert len(peaks) == curation.event_peaks.size
        total += len(peaks)
        missed = [
            int(event["start_index"])
            for event, old in zip(acq._events, curation.event_peaks, strict=True)
            if event["peak_index"] != old
        ]
        if missed:
            misses[int(number)] = missed
    return total, misses


def test_saved_peaks_found_again():
    """33 of 34 kept events; the miss is a stacked event (C11)."""
    exp = curated_manager(sorted(JSON_DIR.glob("*.json")))
    exp.rejected = set()
    exp.analyze()
    assert peak_misses(exp, 8) == (34, {343: [42030]})


def test_saved_peaks_found_again_msn_epsc(msn_epsc_data_json):
    """28 of 32 kept events in the GIN set."""
    json_files, _, _ = msn_epsc_data_json
    exp = curated_manager(json_files)
    exp.analyze()
    misses = {44: [82718], 46: [72927], 53: [28588, 84156]}
    assert peak_misses(exp, 2) == (32, misses)


# ---------------------------------------------------------------------------
# Rejecting, re-analysis, progress and cancelling (C8l)
# ---------------------------------------------------------------------------

STRICT = CurrentClampAcquisitionConfig(velocity_threshold=1000)


def current_clamp_manager(*epochs: int) -> ExpManager:
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.epochs = {i: make_epoch_acqs(i, 1 + 4 * i) for i in epochs or (0, 1)}
    exp.add_analyses([CurrentClampConfig()])
    return exp


def psc_manager() -> ExpManager:
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(sorted(JSON_DIR.glob("*.json")))
    exp.add_analyses([PostSynapticConfig()])
    return exp


def assert_same_data(data, expected):
    assert data.keys() == expected.keys()
    for key, epochs in expected.items():
        assert list(data[key]) == list(epochs)
        for epoch_id, tables in epochs.items():
            assert data[key][epoch_id].keys() == tables.keys()
            for name, table in tables.items():
                pd.testing.assert_frame_equal(data[key][epoch_id][name], table)


def acq_numbers(exp: ExpManager, epoch: int = 0, key: str = "current_clamp"):
    return list(exp.get_all_data()[key][epoch]["Acq Parameters"]["Acq Number"])


def test_get_acquisition():
    exp = current_clamp_manager()
    assert exp.get_acquisition(6) is exp.epochs[1][6]
    with pytest.raises(ValueError, match="99 is not loaded"):
        exp.get_acquisition(99)


def test_reject_and_restore_give_identical_tables():
    exp = current_clamp_manager()
    exp.analyze()
    before = exp.get_all_data()
    analyzed = exp.analysis["current_clamp"][0]._acquisitions[2]

    exp.reject(2)
    after = exp.get_all_data()["current_clamp"]
    assert 2 not in set(after[0]["Acq Parameters"]["Acq Number"])
    assert 2 not in set(after[0]["Spike Parameters"]["Acq Number"])
    assert 2 in exp.epochs[0]

    exp.restore(2)
    assert_same_data(exp.get_all_data(), before)
    assert exp.analysis["current_clamp"][0]._acquisitions[2] is analyzed


def test_restore_analyzes_an_acquisition_that_was_skipped():
    reference = current_clamp_manager()
    reference.analyze()
    exp = current_clamp_manager()
    exp.reject(2)
    exp.analyze()
    assert 2 not in exp.analysis["current_clamp"][0]._acquisitions
    exp.restore(2)
    assert_same_data(exp.get_all_data(), reference.get_all_data())


def test_restore_after_a_whole_epoch_was_rejected():
    reference = current_clamp_manager()
    reference.analyze()
    exp = current_clamp_manager()
    for number in (1, 2, 3, 4):
        exp.reject(number)
    exp.analyze()
    assert list(exp.get_all_data()["current_clamp"]) == [1]
    for number in (4, 3, 2, 1):
        exp.restore(number)
    assert_same_data(exp.get_all_data(), reference.get_all_data())


def test_rejecting_a_whole_epoch_after_the_analysis_leaves_it_out():
    exp = current_clamp_manager()
    exp.analyze()
    before = exp.get_all_data()
    for number in (1, 2, 3, 4):
        exp.reject(number)
    assert list(exp.get_all_data()["current_clamp"]) == [1]
    exp.analysis["current_clamp"][0].features()
    assert exp.analysis["current_clamp"][0].df_dict == {}
    for number in (1, 2, 3, 4):
        exp.restore(number)
    assert_same_data(exp.get_all_data(), before)


def test_reject_applies_to_every_analysis():
    exp = current_clamp_manager(0)
    config = ChirpAcquisitionConfig(chirp=chirp_stimulus(4), f0=1.0, f1=500.0)
    exp.add_analyses([ChirpConfig(acquisition_config=config)])
    exp.analyze()
    exp.reject(1)
    data = exp.get_all_data()
    assert len(data["current_clamp"][0]["Acq Parameters"]) == 2
    assert len(data["chirp"][0]["Acq Parameters"]) == 3


def ramp_and_step_manager(*epochs: int) -> ExpManager:
    exp = current_clamp_manager(*epochs)
    exp.add_analyses([RampConfig()])
    return exp


def test_steps_and_ramps_of_an_epoch_are_analyzed_separately():
    exp = ramp_and_step_manager()
    exp.analyze()
    assert acq_numbers(exp) == [1, 2, 3]
    assert acq_numbers(exp, key="ramp") == [4]
    assert acq_numbers(exp, 1, "ramp") == [8]


def test_epoch_without_accepted_acquisitions_has_no_analyzer():
    exp = ramp_and_step_manager()
    del exp.epochs[0][4]  # epoch 0 has only steps, epoch 1 only a ramp
    exp.epochs[1] = {8: exp.epochs[1][8]}
    exp.analyze()
    assert {k: list(v) for k, v in exp.get_all_data().items()} == {
        "current_clamp": [0],
        "ramp": [1],
    }
    assert exp.analyze_epoch("ramp", 0, RampConfig())
    assert list(exp.analysis["ramp"]) == [1]


@pytest.mark.parametrize("reject_first", [True, False])
def test_restore_a_ramp_and_a_step(reject_first):
    reference = ramp_and_step_manager()
    reference.analyze()
    exp = ramp_and_step_manager()
    if not reject_first:
        exp.analyze()
    exp.reject(2)
    exp.reject(4)
    if reject_first:
        exp.analyze()
    assert acq_numbers(exp) == [1, 3]
    assert list(exp.get_all_data()["ramp"]) == [1]
    exp.restore(4)
    exp.restore(2)
    assert_same_data(exp.get_all_data(), reference.get_all_data())


def test_analyze_acquisition_needs_an_analysis_that_accepts_it():
    exp = ramp_and_step_manager()
    exp.analyze()
    exp.analyze_acquisition("ramp", 4)
    with pytest.raises(ValueError, match="4 cannot be analyzed by 'current_clamp'"):
        exp.analyze_acquisition("current_clamp", 4)
    with pytest.raises(ValueError, match="1 cannot be analyzed by 'ramp'"):
        exp.analyze_acquisition("ramp", 1)


def test_reject_and_restore_need_a_loaded_acquisition():
    exp = current_clamp_manager()
    for change in (exp.reject, exp.restore):
        with pytest.raises(ValueError, match="99 is not loaded"):
            change(99)
    exp.restore(1)  # not rejected: nothing to do
    assert exp.rejected == set()


def test_edits_reach_the_tables_and_survive_a_rejection():
    exp = psc_manager()
    exp.analyze()
    acq = exp.analysis["psc"][8]._acquisitions[344]
    assert isinstance(acq, PostSynapticAcquisition)
    before = len(exp.get_all_data()["psc"][8]["Event Parameters"])
    acq.remove_event(acq.event_ids()[0])
    edited = exp.get_all_data()
    assert len(edited["psc"][8]["Event Parameters"]) == before - 1

    exp.reject(344)
    assert acq_numbers(exp, 8, "psc") == [343]
    exp.restore(344)
    assert_same_data(exp.get_all_data(), edited)


def test_only_changed_epochs_are_recomputed(monkeypatch):
    exp = current_clamp_manager()
    exp.analyze()
    built = []
    build = CurrentClampEpoch._build_tables
    monkeypatch.setattr(
        CurrentClampEpoch,
        "_build_tables",
        lambda self: (built.append(self.epoch_id), build(self))[1],
    )
    exp.get_all_data()
    exp.get_all_data()
    assert built == [0, 1]
    exp.reject(5)
    exp.get_all_data()
    assert built == [0, 1, 1]
    exp.analyze_acquisition("current_clamp", 1)
    exp.get_all_data()
    assert built == [0, 1, 1, 0]


def test_analyze_reports_progress():
    exp = current_clamp_manager()
    messages = []
    exp.set_callback(messages.append)
    exp.reject(3)
    assert exp.analyze()
    assert messages == [f"Analyzed {i} of 5" for i in range(1, 6)]


def test_cancel_keeps_the_previous_results():
    exp = current_clamp_manager()
    exp.analyze()
    before, analyzers = exp.get_all_data(), dict(exp.analysis["current_clamp"])
    messages = []

    def cancel_after_two(message):
        messages.append(message)
        if len(messages) == 2:
            exp.cancel()

    exp.set_callback(cancel_after_two)
    assert not exp.analyze()
    assert messages == ["Analyzed 1 of 6", "Analyzed 2 of 6", "Analysis cancelled"]
    assert exp.analysis["current_clamp"] == analyzers
    assert_same_data(exp.get_all_data(), before)

    # The manager is still usable.
    exp.set_callback(lambda message: None)
    assert exp.analyze()
    assert_same_data(exp.get_all_data(), before)


def test_cancelled_first_analysis_has_no_results():
    exp = current_clamp_manager()
    exp.set_callback(lambda message: exp.cancel())
    assert not exp.analyze()
    assert exp.get_all_data() == {}


def test_analyze_acquisition_with_other_settings():
    exp = current_clamp_manager()
    exp.analyze()
    before = exp.get_all_data()
    assert before["current_clamp"][0]["Acq Parameters"]["Freq (Hz)"].max() > 0

    exp.analyze_acquisition("current_clamp", 2, STRICT)
    data = exp.get_all_data()["current_clamp"]
    assert data[0]["Acq Parameters"]["Freq (Hz)"].fillna(0).max() == 0
    assert data[1] is before["current_clamp"][1]

    # Without a config the epoch's own settings are used again.
    exp.analyze_acquisition("current_clamp", 2)
    assert_same_data(exp.get_all_data(), before)


def test_analyze_epoch_with_other_settings():
    exp = current_clamp_manager()
    exp.analyze()
    before = exp.get_all_data()["current_clamp"]
    exp.reject(6)
    config = CurrentClampConfig(acquisition_config=STRICT)
    assert exp.analyze_epoch("current_clamp", 1, config)
    data = exp.get_all_data()["current_clamp"]
    assert list(data) == [0, 1]
    assert data[0] is before[0]
    assert len(data[1]["Acq Parameters"]) == 2

    # A restored acquisition and a repeated analysis keep the epoch's settings.
    exp.restore(6)
    assert exp.get_all_data()["current_clamp"][1]["Spike Parameters"].empty
    exp.analyze_epoch("current_clamp", 1)
    assert exp.analysis["current_clamp"][1].config is config


def test_partial_analysis_errors():
    exp = current_clamp_manager()
    with pytest.raises(ValueError, match="no 'current_clamp' analysis yet"):
        exp.analyze_acquisition("current_clamp", 1)
    with pytest.raises(ValueError, match="Epoch 9 is not loaded"):
        exp.analyze_epoch("current_clamp", 9)
    with pytest.raises(ValueError, match="No config for analysis 'psc'"):
        exp.analyze_epoch("psc", 0)
    with pytest.raises(ValueError, match="config is for 'psc'"):
        exp.analyze_epoch("current_clamp", 0, PostSynapticConfig())
    exp.analyze()
    with pytest.raises(ValueError, match="config is for 'psc'"):
        exp.analyze_acquisition("current_clamp", 1, PostSynapticAcquisitionConfig())


@pytest.mark.parametrize("scope", ["all", "epoch", "acquisition"])
def test_reanalysis_warns_about_discarded_edits(scope):
    exp = psc_manager()
    exp.analyze()
    before = exp.get_all_data()
    acq = exp.analysis["psc"][8]._acquisitions[344]
    assert isinstance(acq, PostSynapticAcquisition)
    acq.remove_event(0)
    with pytest.warns(UserWarning, match="344.*hand edits are discarded") as record:
        if scope == "all":
            exp.analyze()
        elif scope == "epoch":
            exp.analyze_epoch("psc", 8)
        else:
            exp.analyze_acquisition("psc", 344)
    assert len(record) == 1
    assert_same_data(exp.get_all_data(), before)


def test_curated_positions_are_used_when_one_acquisition_is_analyzed_again():
    exp = psc_manager()
    exp.apply_curation()
    exp.analyze()
    before = exp.get_all_data()
    exp.analyze_acquisition("psc", 344)
    assert_same_data(exp.get_all_data(), before)
    # 343 was rejected in the old session; restoring measures its kept events.
    exp.restore(343)
    events = exp.get_all_data()["psc"][8]["Event Parameters"]
    assert list(events.groupby("Acq Number").size()) == [19, 15]


def test_clear():
    exp = current_clamp_manager()
    messages = []
    exp.set_callback(messages.append)
    exp.add_preprocessor(NoFilter())
    exp.analyze()
    exp.reject(1)
    exp.clear()
    assert (exp.epochs, exp.analysis, exp.rejected) == ({}, {}, set())
    assert (exp.analysis_config, exp.preprocessing_params) == ([], [])
    assert exp.loader is None
    assert exp.get_all_data() == {}
    exp.load_acqs(ABF_FILE)
    assert messages[-1] == "Loaded acquisitions"
