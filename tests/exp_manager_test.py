"""Minimal ExpManager tests for the current API (CHUNK-1).

The full rewrite (loader matrix by suffix, preprocessor application, and the
analyze -> get_all_data end-to-end contract) lands in CHUNK-4 together with
the BUG-05/BUG-06 fixes, so this file only covers behavior that is already
correct in the current orchestration tier.
"""

from pathlib import Path

import pytest

from clampsuite.loader import ABFLoader
from clampsuite.manager import ExpManager

DATA_DIR = Path(__file__).resolve().parents[0] / "data" / "abf"
ABF_FILE = DATA_DIR / "2026_04_08_0002.abf"


def test_default_state():
    exp = ExpManager()
    assert exp.analysis_config == []
    assert exp.analysis == {}
    assert exp.epochs == {}
    assert exp.loader is None


def test_set_callback():
    calls = []
    exp = ExpManager()
    exp.set_callback(calls.append)
    exp.callback_func("hello")
    assert calls == ["hello"]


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


def test_load_acqs_unsupported_suffix_raises():
    exp = ExpManager()
    with pytest.raises(ValueError, match="not supported"):
        exp.load_acqs("not_a_real_file.nwb")


def test_add_analyses_extends_config():
    exp = ExpManager()
    exp.add_analyses([object])
    exp.add_analyses([object, object])
    assert len(exp.analysis_config) == 3


def test_get_all_data_empty_returns_empty_dict():
    assert ExpManager().get_all_data() == {}