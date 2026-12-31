import pytest

from clampsuite import sample_data
from clampsuite.datasets import download_files


@pytest.fixture(scope="session")
def current_clamp_data_scanimage():
    return sample_data("msn_current_clamp")[:33]


@pytest.fixture(scope="session")
def current_clamp_data_json():
    return download_files(
        "CS_JSON/msn_current_clamp", [f"AD0_{i}.json" for i in range(1, 34)]
    )


@pytest.fixture(scope="session")
def msn_current_clamp_experiment():
    """All 56 msn_current_clamp recordings and the results of the old analysis (0.0.5).

    Returns ``(mat_paths, xlsx_path)``.
    """
    (xlsx_path,) = download_files(
        "CS_JSON/msn_current_clamp", ["msn_current_clamp.xlsx"]
    )
    return sample_data("msn_current_clamp"), xlsx_path


@pytest.fixture(scope="session")
def msn_epsc_data_json():
    """The first 10 acquisitions of experiment 2024_03_07_2, its YAML and its xlsx.

    The YAML and the xlsx cover AD0_31-60. Returns
    ``(json_paths, yaml_path, xlsx_path)``.
    """
    *files, yaml_path, xlsx_path = sample_data("msn_epsc")
    return files, yaml_path, xlsx_path


@pytest.fixture(scope="session")
def chirp_data_abf():
    """Returns ``(abf_paths, atf_path)``."""
    *recordings, stimulus = sample_data("chirp")
    return recordings, stimulus


@pytest.fixture(scope="session")
def msn_mepsc_data_scanimage():
    return sample_data("msn_mepsc")[:5]


@pytest.fixture(scope="session")
def olfp_data_scanimage():
    return sample_data("msn_olfp")


@pytest.fixture(scope="session")
def oepsc_data_scanimage():
    return sample_data("msn_oepsc")


@pytest.fixture(scope="session")
def paired_pulse_data_scanimage():
    return sample_data("paired_pulse")


@pytest.fixture(scope="session")
def iir_input_data():
    return [0.335343, 0.95949, 1.23483421, 0.445458, 0.55432584, 0.112348591]


@pytest.fixture(scope="session")
def iir_zero_input_data():
    return [
        0.335343,
        0.95949,
        1.23483421,
        0.445458,
        0.55432584,
        0.112348591,
        0.335343,
        0.95949,
        1.23483421,
        0.445458,
        0.55432584,
        0.112348591,
        0.335343,
        0.95949,
        1.23483421,
        0.445458,
        0.55432584,
        0.112348591,
        0.335343,
        0.95949,
        1.23483421,
        0.445458,
        0.55432584,
        0.112348591,
    ]


NETWORK_FIXTURE_NAMES = {
    "chirp_data_abf",
    "current_clamp_data_scanimage",
    "current_clamp_data_json",
    "msn_current_clamp_experiment",
    "msn_epsc_data_json",
    "msn_mepsc_data_scanimage",
    "olfp_data_scanimage",
    "oepsc_data_scanimage",
    "paired_pulse_data_scanimage",
}


def pytest_collection_modifyitems(config, items):
    """Add the network marker to every test that needs a GIN download.

    Fixture names can arrive either as real fixtures (``item.fixturenames``)
    or as parametrize values passed to ``request.getfixturevalue``, so both
    are checked.
    """
    for item in items:
        names = set(item.fixturenames)
        callspec = getattr(item, "callspec", None)
        if callspec is not None:
            names.update(str(value) for value in callspec.params.values())
        if NETWORK_FIXTURE_NAMES.intersection(names):
            item.add_marker(pytest.mark.network)
