"""Tests for the chirp (impedance profile) analysis tier.

Systems with known transfer functions are driven by a synthetic current chirp so the
cross-spectral impedance can be checked against the analytic ``|Z(f)|``.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, signal

from clampsuite.analysis.chirp.acq import (
    ChirpAcquisition,
    ChirpAcquisitionConfig,
    _read_atf,
    resonance,
)
from clampsuite.analysis.chirp.epoch import ChirpConfig, ChirpEpoch
from clampsuite.analysis.registry import AnalysisRegistry
from clampsuite.loader.acquisition_data import AcquisitionData
from clampsuite.manager import ExpManager
from clampsuite.output.write_to_atf import write_atf
from clampsuite.preprocess.resample import Decimate

FS = 10000.0
DURATION_S = 20.0
F_START, F_END = 0.5, 20.0
R_GOHM = 0.1  # 100 MOhm
TAU_S = 0.01


def chirp_current(
    amp_pa: float = 100.0, n: int | None = None, f_start: float = F_START
) -> np.ndarray:
    n = int(DURATION_S * FS) if n is None else n
    t = np.arange(n) / FS
    k = (F_END - f_start) / DURATION_S
    return amp_pa * np.sin(2 * np.pi * (f_start * t + 0.5 * k * t**2))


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
    acq.analyze(ChirpAcquisitionConfig(current[:, None], 1.0, 20.0, smooth_hz=0.5))
    # second-order low-pass, f0 = 5 Hz, Q = 2: |H| peaks at f0*sqrt(1 - 1/(2Q^2))
    assert acq["frequency_hz"] == pytest.approx(5.0 * np.sqrt(1 - 1 / 8), abs=0.3)
    assert acq["impedance_MOhm"] == pytest.approx(
        100 * 2 / np.sqrt(1 - 1 / 16), rel=0.03
    )
    assert acq["q"] == pytest.approx(2.016, rel=0.05)
    # The default window is almost as wide as this resonance and lowers it by 9 %.
    acq.analyze(config(current[:, None]))
    assert acq["q"] == pytest.approx(1.84, abs=0.03)
    assert acq["frequency_hz"] == pytest.approx(5.0 * np.sqrt(1 - 1 / 8), abs=0.3)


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
    path = write_atf(np.column_stack([current, 3 * current]), FS, tmp_path / "c.atf")
    played = np.loadtxt(path, delimiter="\t", skiprows=3)[:, 2]
    # the padding is part of the file, so the analysis needs to know nothing about it
    for chirp in (path, str(path)):
        acq = ChirpAcquisition(acq_data=make_acq(rc_response(played), acq_number=2))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            acq.analyze(config(chirp))
        freqs, z = acq.z()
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
    with pytest.raises(ValueError, match="Config not loaded"):
        acq.spectra()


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
    assert set(epoch.df_dict) == {
        "Acq Parameters",
        "Frequency",
        "Epoch Frequency",
        "Epoch Parameters",
    }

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
    freqs, z = epoch.pooled_z()
    assert ep.iloc[0].to_dict() == resonance(freqs, z)
    assert ep["impedance_MOhm"].iloc[0] == pytest.approx(100, rel=0.01)
    curve = epoch.df_dict["Epoch Frequency"]
    np.testing.assert_array_equal(curve["frequency_hz"], freqs)
    np.testing.assert_array_equal(curve["impedance_MOhm"], z)


# --- Realistic recordings (C17) ---------------------------------------------


def resonant_cell(freqs: np.ndarray) -> np.ndarray:
    """Impedance (GOhm) of a membrane (20 ms) with a slow resonant conductance."""
    w = 2j * np.pi * freqs
    return R_GOHM * 4 * (1 + 0.1 * w) / ((1 + 0.02 * w) * (1 + 0.1 * w) + 3)


def recording(rng=None, noise_mv: float = 0.0, lead_s: float = 1.0):
    """Chirp after zeros and the voltage at -70 mV: ``(current, voltage)``."""
    current = np.concatenate(
        [np.zeros(int(lead_s * FS)), chirp_current(25.0, f_start=0.0)]
    )
    n = current.size * 2
    freqs = np.fft.rfftfreq(n, 1 / FS)
    voltage = np.fft.irfft(np.fft.rfft(current, n) * resonant_cell(freqs), n)
    voltage = voltage[: current.size] - 70
    if rng is not None:
        # Pink noise
        freqs = np.fft.rfftfreq(current.size, 1 / FS)
        spectrum = rng.normal(size=freqs.size) + 1j * rng.normal(size=freqs.size)
        spectrum[1:] /= np.sqrt(freqs[1:])
        spectrum[0] = 0
        pink = np.fft.irfft(spectrum, current.size)
        voltage += noise_mv * pink / pink.std()
    return current, voltage


def true_resonance() -> dict[str, float]:
    freqs = np.linspace(0.6, 18, 5000)
    return resonance(freqs, 1000 * np.abs(resonant_cell(freqs)))


def test_known_resonance_at_a_resting_potential():
    truth = true_resonance()
    assert truth["q"] > 2.5
    current, voltage = recording()
    acq = ChirpAcquisition(acq_data=make_acq(voltage))
    acq.analyze(config(current, 0.6, 18))
    # The 2 Hz window lowers Q by a few percent, see ``smooth_hz``.
    assert acq["q"] == pytest.approx(truth["q"], rel=0.05)
    assert acq["frequency_hz"] == pytest.approx(truth["frequency_hz"], abs=0.2)
    assert acq["impedance_MOhm"] == pytest.approx(truth["impedance_MOhm"], rel=0.02)


@pytest.mark.parametrize("cut", [3_333, 10_000])
def test_zeros_before_the_chirp_do_not_matter(cut):
    current, voltage = recording(np.random.default_rng(0), noise_mv=0.4)
    results = []
    for start in (0, cut):
        acq = ChirpAcquisition(acq_data=make_acq(voltage[start:]))
        acq.analyze(config(current[start:], 0.6, 18))
        results.append(acq)
    whole, short = results
    assert short["impedance_MOhm"] == pytest.approx(whole["impedance_MOhm"], rel=0.01)
    assert short["q"] == pytest.approx(whole["q"], rel=0.05)


def test_smoothing_reduces_the_scatter_of_q():
    rng = np.random.default_rng(1)
    q = {0.0: [], 2.0: []}
    for _ in range(8):
        current, voltage = recording(rng, noise_mv=0.4)
        for width, values in q.items():
            acq = ChirpAcquisition(acq_data=make_acq(voltage))
            acq.analyze(
                ChirpAcquisitionConfig(chirp=current, f0=0.6, f1=18, smooth_hz=width)
            )
            values.append(acq["q"])
    assert np.std(q[2.0]) < 0.5 * np.std(q[0.0])
    assert np.mean(q[2.0]) == pytest.approx(true_resonance()["q"], rel=0.1)


def test_epoch_pools_sweeps_of_different_length_and_skips_rejected():
    current, voltage = recording()
    epoch = ChirpEpoch(config=ChirpConfig(acquisition_config=config(current, 0.6, 18)))
    epoch.load_acquisitions(
        1,
        {
            1: make_acq(voltage, 1),
            2: make_acq(voltage[:-5000], 2),
            3: make_acq(voltage * 5, 3),
        },
    )
    epoch.analyze()
    epoch.rejected.add(3)
    epoch.features()
    assert len(epoch.df_dict["Acq Parameters"]) == 2
    pooled = epoch.df_dict["Epoch Parameters"].iloc[0]
    assert pooled["q"] == pytest.approx(true_resonance()["q"], rel=0.05)
    epoch.rejected.update({1, 2})
    with pytest.raises(ValueError, match="No accepted"):
        epoch.pooled_z()


def test_chirp_follows_a_resampled_recording():
    current, voltage = recording()
    acq_data = make_acq(voltage).add_preprocessor(Decimate(q=4))
    acq = ChirpAcquisition(acq_data=acq_data)
    acq.analyze(config(current, 0.6, 18))
    assert acq_data.fs == FS / 4
    truth = true_resonance()
    assert acq["q"] == pytest.approx(truth["q"], rel=0.05)
    assert acq["frequency_hz"] == pytest.approx(truth["frequency_hz"], abs=0.2)


def test_column_follows_the_sweep_of_the_file():
    current = chirp_current()
    stim = np.column_stack([current, 2 * current])
    acq_data = make_acq(rc_response(2 * current), acq_number=6)
    acq_data.sweep = 1
    acq = ChirpAcquisition(acq_data=acq_data)
    acq.analyze(config(stim))
    assert acq["impedance_MOhm"] == pytest.approx(100, rel=0.02)
    acq_data.sweep = 2
    with pytest.raises(ValueError, match="Sweep 3 of acquisition 6 has no matching"):
        acq.analyze(config(stim))


# --- Checks of the .atf file ------------------------------------------------


@pytest.fixture(scope="module")
def two_column_atf(tmp_path_factory):
    current = chirp_current()
    path = tmp_path_factory.mktemp("atf") / "two.atf"
    return write_atf(np.column_stack([current, 2 * current]), FS, path)


def analyze_atf(path, acq_data):
    ChirpAcquisition(acq_data=acq_data).analyze(config(path))


def test_warns_about_another_sampling_rate(two_column_atf):
    acq_data = make_acq(np.random.default_rng(0).normal(size=420_000))
    acq_data._fs = 20_000.0
    with pytest.warns(UserWarning, match="ran 2 times as fast"):
        analyze_atf(two_column_atf, acq_data)


def test_sampling_rate_is_compared_before_resampling(two_column_atf):
    voltage = np.random.default_rng(0).normal(size=210_000)
    acq_data = make_acq(voltage).add_preprocessor(Decimate(q=4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyze_atf(two_column_atf, acq_data)


def test_warns_when_the_recording_is_too_short(two_column_atf):
    voltage = np.random.default_rng(0).normal(size=203_226)
    # The chirp ends at sample 203 226; only zeros of the padding are missing.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyze_atf(two_column_atf, make_acq(voltage))
    with pytest.warns(UserWarning, match="end of the chirp was not played"):
        analyze_atf(two_column_atf, make_acq(voltage[:200_000]))


def test_warns_about_columns_that_were_not_played(two_column_atf, tmp_path):
    acq_data = make_acq(np.random.default_rng(0).normal(size=210_000))
    acq_data.sweep, acq_data.n_sweeps = 0, 1
    with pytest.warns(UserWarning, match="has 1 sweeps, but the chirp file has 2"):
        analyze_atf(two_column_atf, acq_data)
    # Equal columns: nothing is missing.
    current = chirp_current()
    same = write_atf(np.column_stack([current] * 2), FS, tmp_path / "same.atf")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyze_atf(same, acq_data)


@pytest.mark.parametrize(
    ("title", "time", "expected"),
    [
        ('""', [0, 1, 2, 3], 1.0),
        ('"Time (ms)"', [0, 0.1, 0.2, 0.3], 10_000.0),
        ('""', [0, 0, 0, 0.5, 1.0], 2.0),  # 0 until the stimulus starts
        ('""', [0, 0, 0], None),
    ],
)
def test_sampling_rate_of_an_atf_file(tmp_path, title, time, expected):
    path = tmp_path / "rate.atf"
    rows = "".join(f"{t}\t1\n" for t in time)
    path.write_text(f'ATF\t1.0\n0\t2\n{title}\t""\n{rows}')
    _, fs = _read_atf(path, 0)
    assert fs == (None if expected is None else pytest.approx(expected))


def test_changed_atf_file_is_read_again(tmp_path):
    acq = ChirpAcquisition(acq_data=make_acq(np.zeros(64)))
    path = write_atf(np.ones(62), FS, tmp_path / "x.atf")
    assert acq._load_chirp(path)[0].max() == 1
    write_atf(np.full(62, 2.0), FS, path)
    os.utime(path, ns=(1, 1))
    assert acq._load_chirp(path)[0].max() == 2


# --- GIN recordings ---------------------------------------------------------


def test_chirp_recordings(chirp_data_abf):
    recordings, stimulus = chirp_data_abf
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.load_acqs(recordings)
    exp.add_analyses([ChirpConfig(acquisition_config=config(stimulus, 0.5, 18))])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert exp.analyze()
    (tables,) = exp.get_all_data()["chirp"].values()
    acqs = tables["Acq Parameters"]
    assert len(acqs) == 6
    # Two cells without a clear resonance
    assert acqs["q"].between(1.0, 1.15).all()
    assert acqs["impedance_MOhm"][:3].between(140, 160).all()
    assert acqs["impedance_MOhm"][3:].between(100, 115).all()

    (epoch,) = exp.analysis["chirp"].values()
    chirp = np.loadtxt(stimulus, delimiter="\t", skiprows=3)[:, 1:]
    for acq in epoch._acquisitions.values():
        assert isinstance(acq, ChirpAcquisition)
        # No pulse from the unused epoch table (BUG-67)
        assert [s.amp for s in acq.acq_data.pulse_segments] == [0.0]

        # Without the zeros before the chirp. The largest changes measured are 1.8 %
        # (Q) and 0.7 % (impedance); without smoothing Q changed by up to 75 %.
        voltage = acq.acq_data.acquisition
        for cut in (5_000, 10_000):
            short = ChirpAcquisition(acq_data=make_acq(voltage[cut:]))
            short.analyze(config(chirp[cut:, acq.acq_data.sweep], 0.5, 18))
            assert short["q"] == pytest.approx(acq["q"], rel=0.03)
            assert short["impedance_MOhm"] == pytest.approx(
                acq["impedance_MOhm"], rel=0.015
            )

        # Alignment: phase of a membrane (R, tau) with a delay. A stimulus shifted by
        # 1/64 of the sweep would give 344 ms.
        freqs, z = acq.z_complex()
        band = freqs > 1
        w, phase = 2 * np.pi * freqs[band], np.unwrap(np.angle(z[band]))
        (tau, delay), _ = optimize.curve_fit(
            lambda w, tau, delay: -np.arctan(w * tau) - w * delay,
            w,
            phase,
            p0=(0.02, 0.0),
        )
        assert 0 < tau < 0.1
        assert abs(delay) < 0.005
