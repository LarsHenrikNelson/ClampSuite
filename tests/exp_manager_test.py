"""ExpManager tests (CHUNK-4).

Covers the orchestration-tier contract after the BUG-05/BUG-06 fixes:
loader auto-detection by suffix, preprocessor application, and the
``analyze()`` -> ``get_all_data()`` end-to-end flow with synthetic step
and ramp sweeps for the current_clamp and chirp analyses.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from clampsuite.analysis.chirp.acq import ChirpAcquisitionConfig
from clampsuite.analysis.chirp.epoch import ChirpConfig
from clampsuite.analysis.current_clamp.epoch import CurrentClampConfig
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
        assert len(analyzer._acquisitions) == 4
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
        assert len(acq_df) == 4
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
    assert set(df_dict) == {"Acq Parameters", "Frequency", "Epoch Parameteres"}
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
