"""functions/utilities tests (C8d).

``round_sig`` serves the frozen GUI display fields; ``map_keys`` renames
every analysis-tier output column before it reaches the produced tables,
so the mapping is pinned against real keys from the analysis classes.

Known-uncovered line (documented, not testable): ``round_sig``'s
``isnan(temp)`` branch - ``floor(log10(abs(x)))`` is finite for every
finite nonzero ``x``, which is all that survives the preceding NaN and
zero branches.
"""

import numpy as np
import pytest

from clampsuite.functions.utilities import map_keys, round_sig


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1234.5, 1200.0),
        (-1234.5, -1200.0),
        (0.0499, 0.05),
        (9.999, 10.0),
        (0.1, 0.1),
        (1.0, 1.0),
        (3.14159, 3.1),
    ],
)
def test_round_sig_two_significant_figures(value, expected):
    assert round_sig(value) == pytest.approx(expected)


def test_round_sig_zero_and_nan_are_passed_through():
    assert round_sig(0.0) == 0
    assert np.isnan(round_sig(np.nan))


def test_round_sig_honors_the_sig_argument():
    # floor(log10(1234.5678)) == 3 -> round(x, sig - 3 - 1)
    assert round_sig(1234.5678, sig=4) == pytest.approx(1235.0)
    assert round_sig(0.0499, sig=3) == pytest.approx(0.0499)


def test_map_keys_formats_real_analysis_tier_keys():
    keys = [
        "delta_v_mv",
        "spike_hw",
        "acq_number",
        "tau_1",
        "rise_time_ms",
        "resting_mv",
        "fi_curve",
        "mV/ms2",
        "pa/ms",
        "mem_tau_index",
        "rise_rate_pa/ms_regress",
        "number",
        "hw",
        "iei_cv",
        "acq_length_s",
    ]
    mapping = map_keys(keys)
    assert mapping == {
        "delta_v_mv": "Delta V (mV)",
        "spike_hw": "Spike HW",
        "acq_number": "Acq Number",
        "tau_1": "Tau 1",
        "rise_time_ms": "Rise Time (ms)",
        "resting_mv": "Resting (mV)",
        "fi_curve": "FI Curve",
        "mV/ms2": "(mV/ms2)",
        "pa/ms": "(pA/ms)",
        # "index" is mapped to the (ms) unit because the output layer
        # converts *index* keys to absolute milliseconds.
        "mem_tau_index": "Mem Tau (ms)",
        "rise_rate_pa/ms_regress": "Rise Rate (pA/ms) Regress",
        "number": "Number",
        "hw": "HW",
        "iei_cv": "IEI CV",
        "acq_length_s": "Acq Length (s)",
    }


def test_map_keys_covers_every_input_key():
    keys = ["amp_pa", "tau_decay_ms", "sfa_1", "cv", "threshold_mv"]
    mapping = map_keys(keys)
    assert set(mapping) == set(keys)
    assert mapping["amp_pa"] == "Amp (pA)"
    assert mapping["tau_decay_ms"] == "Tau Decay (ms)"
    assert mapping["sfa_1"] == "SFA 1"
    assert mapping["cv"] == "CV"
    assert mapping["threshold_mv"] == "Threshold (mV)"


def test_map_keys_lowercases_the_exp_and_log_tokens():
    mapping = map_keys(["log_amp_mv", "exp_1"])
    assert mapping["log_amp_mv"] == "log Amp (mV)"
    assert mapping["exp_1"] == "exp 1"
