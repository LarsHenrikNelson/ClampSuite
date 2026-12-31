import pytest

from tests.data_downloads import (
    ABF_DATA_URL,
    CHIRP_FILES,
    CSJSON_DATA_URL,
    MSN_CURRENT_CLAMP_EXTRA_FILES,
    MSN_EPSC_EXTRA_FILES,
    SCANIMAGE_DATA_URL,
    URLS,
    download_extra_files,
    download_test_acquisitions,
)


@pytest.fixture(scope="session")
def current_clamp_data_scanimage():
    acq_type = "msn_current_clamp"
    prefix = URLS[acq_type][1]
    test_files = URLS[acq_type][0]
    files = download_test_acquisitions(
        parent_url=SCANIMAGE_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=[test_files[0], test_files[-1] - 23],
        filetype="mat",
    )
    return files


@pytest.fixture(scope="session")
def current_clamp_data_json():
    acq_type = "msn_current_clamp"
    prefix = URLS[acq_type][1]
    test_files = URLS[acq_type][0]
    files = download_test_acquisitions(
        parent_url=CSJSON_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=[test_files[0], test_files[-1] - 23],
        filetype="json",
    )
    return files


@pytest.fixture(scope="session")
def msn_current_clamp_experiment():
    """All 56 msn_current_clamp recordings and the old results.

    Returns ``(mat_paths, xlsx_path)``.
    """
    acq_type = "msn_current_clamp"
    acqs, prefix = URLS[acq_type]
    files = download_test_acquisitions(
        parent_url=SCANIMAGE_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=acqs,
        filetype="mat",
    )
    (xlsx_path,) = download_extra_files(
        CSJSON_DATA_URL, acq_type, MSN_CURRENT_CLAMP_EXTRA_FILES
    )
    return files, xlsx_path


@pytest.fixture(scope="session")
def msn_epsc_data_json():
    """The 10 msn_epsc JSONs plus the experiment's YAML and xlsx.

    Returns ``(json_paths, yaml_path, xlsx_path)``.
    """
    acq_type = "msn_epsc"
    prefix = URLS[acq_type][1]
    test_files = URLS[acq_type][0]
    files = download_test_acquisitions(
        parent_url=CSJSON_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=test_files,
        filetype="json",
    )
    yaml_path, xlsx_path = download_extra_files(
        CSJSON_DATA_URL, acq_type, MSN_EPSC_EXTRA_FILES
    )
    return files, yaml_path, xlsx_path


@pytest.fixture(scope="session")
def chirp_data_abf():
    """Returns ``(abf_paths, atf_path)``."""
    *recordings, stimulus = download_extra_files(ABF_DATA_URL, "chirp", CHIRP_FILES)
    return recordings, stimulus


@pytest.fixture(scope="session")
def msn_mepsc_data_scanimage():
    acq_type = "msn_mepsc"
    prefix = URLS[acq_type][1]
    test_files = URLS[acq_type][0]
    files = download_test_acquisitions(
        parent_url=SCANIMAGE_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=[test_files[0], test_files[-1] - 5],
        filetype="mat",
    )
    return files


@pytest.fixture(scope="session")
def olfp_data_scanimage():
    acq_type = "msn_olfp"
    prefix = URLS[acq_type][1]
    test_files = URLS[acq_type][0]
    files = download_test_acquisitions(
        parent_url=SCANIMAGE_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=[test_files[0], test_files[-1]],
        filetype="mat",
    )
    return files


@pytest.fixture(scope="session")
def oepsc_data_scanimage():
    acq_type = "msn_oepsc"
    prefix = URLS[acq_type][1]
    test_files = URLS[acq_type][0]
    files = download_test_acquisitions(
        parent_url=SCANIMAGE_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=[test_files[0], test_files[-1]],
        filetype="mat",
    )
    return files


@pytest.fixture(scope="session")
def paired_pulse_data_scanimage():
    acq_type = "paired_pulse"
    prefix = URLS[acq_type][1]
    test_files = URLS[acq_type][0]
    files = download_test_acquisitions(
        parent_url=SCANIMAGE_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=[test_files[0], test_files[-1]],
        filetype="mat",
    )
    return files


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
