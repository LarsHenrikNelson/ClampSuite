"""Tests for the chirp (impedance profile) analysis tier.

Systems with known transfer functions are driven by a synthetic current chirp so the
cross-spectral impedance can be checked against the analytic ``|Z(f)|``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from clampsuite.analysis.chirp.acq import ChirpAcquisition, ChirpAcquisitionConfig
from clampsuite.analysis.chirp.epoch import ChirpConfig, ChirpEpoch
from clampsuite.analysis.registry import AnalysisRegistry
from clampsuite.loader.acquisition_data import AcquisitionData
from clampsuite.output.write_to_atf import write_atf

FS = 10000.0
DURATION_S = 20.0
F_START, F_END = 0.5, 20.0
R_GOHM = 0.1  # 100 MOhm
TAU_S = 0.01


def chirp_current(amp_pa: float = 100.0, n: int | None = None) -> np.ndarray:
    n = int(DURATION_S * FS) if n is None else n
    t = np.arange(n) / FS
    k = (F_END - F_START) / DURATION_S
    return amp_pa * np.sin(2 * np.pi * (F_START * t + 0.5 * k * t**2))


def respond(current: np.ndarray, num, den) -> np.ndarray:
    """Voltage (mV) of a continuous-time transfer function driven by pA current."""
    b, a = signal.bilinear(num, den, FS)
    return signal.lfilter(b, a, current)


def rc_response(current: np.ndarray) -> np.ndarray:
    return respond(current, [R_GOHM], [TAU_S, 1])


def resonant_response(current: np.ndarray, f0_hz: float = 5.0, q: float = 2.0):
    w0 = 2 * np.pi * f0_hz
    return respond(current, [R_GOHM * w0**2], [1, w0 / q, w0**2])


def make_acq(array: np.ndarray, acq_number: int = 1) -> AcquisitionData:
    return AcquisitionData(
        acq_number=acq_number,
        array=array,
        epoch=0,
        name=f"chirp_{acq_number}",
        pulse_pattern=0,
        rc_amp=0.0,
        rc_check_pulse_end_index=0,
        rc_check_pulse_start_index=0,
        _fs=FS,
        time_stamp=0.0,
        pulse_segments=[],
        units="mV",
    )


def config(chirp, f0: float = 1.0, f1: float = 20.0) -> ChirpAcquisitionConfig:
    return ChirpAcquisitionConfig(chirp=chirp, f0=f0, f1=f1)


def rc_magnitude(freqs: np.ndarray) -> np.ndarray:
    return R_GOHM * 1000 / np.sqrt(1 + (2 * np.pi * freqs * TAU_S) ** 2)


def test_registry_and_keys():
    assert ChirpAcquisition.analysis_key() == "chirp"
    assert ChirpAcquisitionConfig.analysis_key() == "chirp"
    assert ChirpConfig.analysis_key() == "chirp"
    assert ChirpEpoch.analysis_key() == "chirp"
    assert AnalysisRegistry.get_epoch("chirp") is ChirpEpoch


def test_passive_rc_impedance_matches_analytic():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
    acq.analyze(config(current[:, None]))
    freqs, z = acq.z()
    assert freqs.min() > 1.0 and freqs.max() < 20.0
    # bilinear-transform warping is negligible at these frequencies
    np.testing.assert_allclose(z, rc_magnitude(freqs), rtol=0.02)
    # a passive membrane has no resonance: Q ~ 1 and the (flat, within leakage noise)
    # maximum sits at the low-frequency plateau near R = 100 MOhm
    assert acq["q"] == pytest.approx(1.0, abs=0.02)
    assert acq["frequency_hz"] < 5.0
    assert acq["impedance_MOhm"] == pytest.approx(100.0, rel=0.01)
    assert acq["impedance_MOhm"] == pytest.approx(z.max())


def test_resonant_cell_reports_q_and_peak_frequency():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(resonant_response(current)))
    acq.analyze(config(current[:, None]))
    # second-order low-pass, f0 = 5 Hz, Q = 2: |H| peaks at f0*sqrt(1 - 1/(2Q^2))
    assert acq["frequency_hz"] == pytest.approx(5.0 * np.sqrt(1 - 1 / 8), abs=0.3)
    assert acq["impedance_MOhm"] == pytest.approx(
        100 * 2 / np.sqrt(1 - 1 / 16), rel=0.03
    )
    assert acq["q"] == pytest.approx(2.016, rel=0.05)


def test_impedance_is_invariant_to_stimulus_amplitude():
    small, large = chirp_current(10.0), chirp_current(1000.0)
    z = []
    for current in (small, large):
        acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
        acq.analyze(config(current[:, None]))
        z.append(acq.z()[1])
    np.testing.assert_allclose(z[0], z[1], rtol=1e-6)


def test_complex_impedance_has_membrane_phase():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
    acq.analyze(config(current[:, None]))
    freqs, zc = acq.z_complex()
    np.testing.assert_allclose(np.abs(zc), acq.z()[1])
    # RC low-pass: Z = R / (1 + j w tau) -> phase = -atan(w tau)
    np.testing.assert_allclose(
        np.angle(zc), -np.arctan(2 * np.pi * freqs * TAU_S), atol=0.05
    )


@pytest.mark.parametrize("extra", [-3000, 3000])
def test_acquisition_length_mismatch_truncates_to_shorter(extra):
    """Chirp longer or shorter than the acquisition: both truncate to the shorter."""
    current = chirp_current()
    response = rc_response(current)
    if extra < 0:
        response = response[:extra]  # acquisition shorter than the chirp
    else:
        response = np.concatenate([response, np.zeros(extra)])  # longer
    acq = ChirpAcquisition(acq_data=make_acq(response))
    acq.analyze(config(current[:, None]))
    freqs, z = acq.z()
    assert z.size > 0 and np.isfinite(z).all()
    if extra > 0:  # the extra samples are ignored, so the result is exact
        np.testing.assert_allclose(z, rc_magnitude(freqs), rtol=0.02)


def test_band_edges_are_exclusive():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
    acq.analyze(config(current[:, None], f0=2.0, f1=10.0))
    freqs, _ = acq.z()
    assert freqs.min() > 2.0 and freqs.max() < 10.0


def test_chirp_selected_by_acquisition_number():
    current = chirp_current()
    stim = np.column_stack([current, 2 * current])
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(2 * current), acq_number=2))
    acq.analyze(config(stim))
    freqs, z = acq.z()
    np.testing.assert_allclose(z, rc_magnitude(freqs), rtol=0.02)


def test_one_dimensional_chirp_is_shared_by_acquisitions():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current), acq_number=7))
    acq.analyze(config(current))
    freqs, z = acq.z()
    np.testing.assert_allclose(z, rc_magnitude(freqs), rtol=0.02)


def test_atf_chirp_round_trip(tmp_path):
    current = chirp_current()
    stim = np.column_stack([current, 3 * current])
    write_atf(stim, FS, filename="chirp", path=tmp_path)
    for path in (tmp_path / "chirp.atf", str(tmp_path / "chirp.atf")):
        acq = ChirpAcquisition(
            acq_data=make_acq(rc_response(3 * current), acq_number=2)
        )
        acq.analyze(config(path))
        freqs, z = acq.z()
        # write_atf pads to a 64-sample multiple; the padding is truncated away
        np.testing.assert_allclose(z, rc_magnitude(freqs), rtol=0.02)


def test_missing_chirp_column_raises():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current), acq_number=3))
    with pytest.raises(ValueError, match="no matching chirp column"):
        acq.analyze(config(np.column_stack([current, current])))
    acq0 = ChirpAcquisition(acq_data=make_acq(rc_response(current), acq_number=0))
    with pytest.raises(ValueError, match="no matching chirp column"):
        acq0.analyze(config(np.column_stack([current, current])))


def test_empty_band_raises():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
    with pytest.raises(ValueError, match="No frequency bins"):
        acq.analyze(config(current[:, None], f0=6000.0, f1=7000.0))


def test_inverted_band_raises():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
    with pytest.raises(ValueError, match="must be less than"):
        acq.analyze(config(current[:, None], f0=20.0, f1=1.0))


def test_z_before_analyze_raises():
    acq = ChirpAcquisition(acq_data=make_acq(np.zeros(100)))
    with pytest.raises(ValueError, match="Config not loaded"):
        acq.z()
    with pytest.raises(ValueError, match="Config not loaded"):
        acq.z_complex()


def test_reanalyze_with_new_band_refreshes_spectrum():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
    acq.analyze(config(current[:, None], f0=1.0, f1=20.0))
    wide = acq.z()[0].size
    acq.analyze(config(current[:, None], f0=1.0, f1=10.0))
    assert acq.z()[0].size < wide


def test_data_contract_and_key_formatting():
    current = chirp_current()
    acq = ChirpAcquisition(acq_data=make_acq(rc_response(current)))
    acq.analyze(config(current[:, None]))
    scalars, freq = acq.data()
    assert set(scalars) == {"q", "frequency_hz", "impedance_MOhm"}
    assert scalars["impedance_MOhm"] == pytest.approx(acq["impedance_MOhm"])
    freqs, z = acq.z()
    assert (freq["acq_number"] == acq.acq_data.acq_number).all()
    assert freq["acq_number"].size == freqs.size
    np.testing.assert_array_equal(freq["frequency_hz"], freqs)
    np.testing.assert_array_equal(freq["impedance_MOhm"], z)
    formatted, _ = acq.data(format_keys=True)
    assert len(formatted) == 3 and set(formatted) != set(scalars)
    assert list(formatted.values()) == list(scalars.values())


def test_setitem_rejects_unknown_key():
    acq = ChirpAcquisition(acq_data=make_acq(np.zeros(10)))
    with pytest.raises(KeyError):
        acq["not_a_key"] = 1.0


def build_epoch(n_acq: int = 3) -> ChirpEpoch:
    current = chirp_current()
    stim = np.column_stack([current * (i + 1) for i in range(n_acq)])
    epoch = ChirpEpoch(config=ChirpConfig(acquisition_config=config(stim)))
    epoch.load_acquisitions(
        4,
        {
            i + 1: make_acq(rc_response(current * (i + 1)), acq_number=i + 1)
            for i in range(n_acq)
        },
    )
    return epoch


def test_epoch_load_acquisitions_sets_id_and_instances():
    epoch = build_epoch(2)
    assert epoch.epoch_id == 4
    assert set(epoch._acquisitions) == {1, 2}
    assert all(isinstance(a, ChirpAcquisition) for a in epoch._acquisitions.values())


def test_epoch_features_tables():
    epoch = build_epoch(3)
    epoch.analyze()
    epoch.features()
    assert set(epoch.df_dict) == {"Acq Parameters", "Frequency", "Epoch Parameters"}

    acq_df = epoch.df_dict["Acq Parameters"]
    assert len(acq_df) == 3
    assert list(acq_df.columns) == ["q", "frequency_hz", "impedance_MOhm"]
    # same passive cell at three stimulus amplitudes -> identical features
    np.testing.assert_allclose(
        acq_df["impedance_MOhm"], acq_df["impedance_MOhm"].iloc[0], rtol=1e-6
    )

    freq_df = epoch.df_dict["Frequency"]
    first = epoch._acquisitions[1]
    assert isinstance(first, ChirpAcquisition)
    n_bins = first.z()[0].size
    assert len(freq_df) == 3 * n_bins
    assert list(freq_df.columns) == ["acq_number", "frequency_hz", "impedance_MOhm"]
    assert freq_df["acq_number"].tolist() == [1] * n_bins + [2] * n_bins + [3] * n_bins

    ep = epoch.df_dict["Epoch Parameters"]
    assert isinstance(ep, pd.DataFrame) and ep.shape == (1, 3)
    assert ep["impedance_MOhm"].iloc[0] == pytest.approx(
        acq_df["impedance_MOhm"].mean()
    )
    assert ep["q"].iloc[0] == pytest.approx(acq_df["q"].mean())
