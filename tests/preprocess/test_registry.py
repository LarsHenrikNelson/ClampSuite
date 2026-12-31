"""PreprocessorRegistry behavior tests (CHUNK-3)."""

import numpy as np
import pytest

from clampsuite.preprocess import PreprocessorRegistry
from clampsuite.preprocess.detrend import Mean
from clampsuite.preprocess.filter import FIRFilter, IIRFilter, MedianFilter

EXPECTED = {
    "filter": {"median", "None", "ewma", "savgol", "wiener", "fir", "remez", "iir"},
    "detrend": {"mean", "median", "exp_decay", "polynomial", "lsq_spline"},
    "resample": {"b_spline", "pchip_spline", "polyphase", "decimate"},
}


def test_all_modules_registered():
    assert set(PreprocessorRegistry.preprocessors()) == set(EXPECTED)


@pytest.mark.parametrize("module", list(EXPECTED))
def test_module_names(module):
    assert set(PreprocessorRegistry.get_preprocessor(module)) == EXPECTED[module]


def test_registered_classes_resolve():
    assert PreprocessorRegistry.get_preprocessor("filter")["median"] is MedianFilter
    assert PreprocessorRegistry.get_preprocessor("filter")["fir"] is FIRFilter
    assert PreprocessorRegistry.get_preprocessor("filter")["iir"] is IIRFilter
    assert PreprocessorRegistry.get_preprocessor("detrend")["mean"] is Mean


@pytest.mark.parametrize(
    "module, name", [(module, name) for module in EXPECTED for name in EXPECTED[module]]
)
def test_runs_with_default_settings(module, name):
    fs = 10000.0
    t = np.arange(10000) / fs
    noise = np.random.default_rng(0).normal(0, 0.1, t.size)
    data = -70 - 20 * np.exp(-t / 0.2) + noise
    step = PreprocessorRegistry.get_preprocessor(module)[name]()
    out = step(data, fs)
    assert out.size == data.size * getattr(step, "fs_multiplier", 1)
    assert np.all(np.isfinite(out))


def test_unknown_module_raises_key_error():
    with pytest.raises(KeyError, match="Preprocessor not found"):
        PreprocessorRegistry.get_preprocessor("bogus_module")
