"""Resample preprocessor tests (CHUNK-3).

Covers spline/decimation/polyphase resampling and the
``fs_multiplier`` -> ``AcquisitionData.fs`` contract.
"""

import numpy as np
import pytest

from clampsuite.loader import PulseSegment
from clampsuite.preprocess.resample import BSpline, Decimate, Pchip, Polyphase

FS = 10000.0


def slow_sine(n: int = 10000, freq: float = 5.0) -> np.ndarray:
    return np.sin(2 * np.pi * freq * np.arange(n) / FS)


# --------------------------------------------------------- splines -------
def test_bspline_upsamples():
    data = slow_sine()
    proc = BSpline(k=3, order=4)
    out = proc(data, FS)
    assert out.size == data.size * 4
    assert proc.fs_multiplier == 4
    assert np.allclose(out[::4], data, atol=1e-8)


def test_pchip_upsamples():
    data = slow_sine()
    proc = Pchip(order=4)
    out = proc(data, FS)
    assert out.size == data.size * 4
    assert proc.fs_multiplier == 4
    assert np.allclose(out[::4], data, atol=1e-8)


def test_pchip_k_is_deprecated():
    data = slow_sine(200)
    expected = Pchip(order=3)(data, FS)
    with pytest.warns(FutureWarning, match="removed in a future release") as record:
        by_name = Pchip(k=5, order=3)
    assert record[0].filename.endswith("test_resample.py")
    with pytest.warns(FutureWarning):
        by_position = Pchip(5, 3)
    assert np.array_equal(by_name(data, FS), expected)
    assert np.array_equal(by_position(data, FS), expected)


def test_pchip_without_k_does_not_warn(recwarn):
    Pchip()
    assert not recwarn


def test_pchip_does_not_overshoot():
    # BUG-72: Pchip was the same spline as BSpline, which rings around a step.
    data = np.r_[np.zeros(20), np.ones(20), 0.0]
    out = Pchip(order=4)(data, FS)
    assert out.min() >= -1e-12  # rounding
    assert out.max() <= 1 + 1e-12
    assert np.all(np.diff(out[:80]) >= -1e-12)
    assert np.allclose(out[-4:], data[-1], atol=1e-12)
    spline = BSpline(order=4)(data, FS)
    assert spline[:160].max() > 1.05


# -------------------------------------------------------- decimate -------
def test_decimate_downsamples():
    data = slow_sine()
    proc = Decimate(q=4)
    out = proc(data, FS)
    assert out.size == data.size // 4
    assert proc.fs_multiplier == pytest.approx(0.25)
    assert np.allclose(out, data[::4], atol=0.1)


# -------------------------------------------------------- polyphase ------
def test_polyphase_default_up_down():
    data = slow_sine()
    proc = Polyphase()
    out = proc(data, FS)
    assert out.size == data.size * 4
    assert proc.fs_multiplier == pytest.approx(4.0)
    # output index 4*i corresponds to input index i
    assert np.allclose(out[40:39960:4], data[10:-10], atol=0.05)


def test_polyphase_respects_up_down():
    data = slow_sine()
    proc = Polyphase(up=3, down=1)
    out = proc(data, FS)
    assert out.size == data.size * 3
    assert proc.fs_multiplier == pytest.approx(3.0)


# ------------------------------------ fs_multiplier -> AcquisitionData ----
def test_fs_multiplier_updates_acquisition_fs(make_acq):
    acq = make_acq(fs=FS)
    acq.add_preprocessor(BSpline(order=4))
    data = acq.acquisition
    assert data.size == 40000
    assert acq.fs == pytest.approx(40000.0)
    # 100 ms start, 101 ms end at 40 kHz
    assert acq.pulse_indices(1) == (4000, 4040)


def test_fs_multiplier_downsample_updates_acquisition_fs(make_acq):
    segments = [
        PulseSegment(0.0, 100.0, 0.0),
        PulseSegment(100.0, 2.0, -50.0),
        PulseSegment(102.0, 898.0, 0.0),
    ]
    acq = make_acq(segments=segments, fs=FS)
    acq.add_preprocessor(Decimate(q=4))
    data = acq.acquisition
    assert data.size == 2500
    assert acq.fs == pytest.approx(2500.0)
    assert acq.pulse_indices(1) == (250, 255)
