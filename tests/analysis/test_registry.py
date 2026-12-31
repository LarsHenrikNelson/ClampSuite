"""Registry safety-net tests for the analysis tier (CHUNK-2).

``import clampsuite`` must register every analysis (acquisition, epoch,
acquisition-config, epoch-config) purely through import side effects, and
every registered epoch key must resolve all four registry lookups.
"""

import pytest

import clampsuite  # noqa: F401  -- import side effect registers analyses
from clampsuite.analysis import AnalysisRegistry

ANALYSIS_KEYS = [
    "current_clamp",
    "chirp",
    "evoked_psc",
    "lfp",
    "psc",
    "ramp",
    "spontaneous_spikes",
]


def test_import_clampsuite_registers_all_analyses():
    available = AnalysisRegistry.list_available()
    assert set(available["acquisitions"]) == set(ANALYSIS_KEYS)
    assert set(available["epochs"]) == set(ANALYSIS_KEYS)


@pytest.mark.parametrize("key", ANALYSIS_KEYS)
def test_epoch_key_resolves_acq_acq_config_epoch_config(key):
    assert AnalysisRegistry.get_epoch(key).analysis_key() == key
    assert AnalysisRegistry.get_acquisition(key).analysis_key() == key
    assert AnalysisRegistry.get_acq_config(key).analysis_key() == key
    assert AnalysisRegistry.get_epoch_config(key).analysis_key() == key


@pytest.mark.parametrize(
    "getter",
    [
        AnalysisRegistry.get_acquisition,
        AnalysisRegistry.get_epoch,
        AnalysisRegistry.get_acq_config,
        AnalysisRegistry.get_epoch_config,
    ],
)
def test_unknown_keys_raise_value_error(getter):
    with pytest.raises(ValueError, match="not in registered analyses."):
        getter("not_an_analysis")
