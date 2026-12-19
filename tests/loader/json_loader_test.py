"""Legacy JSON import (C8i).

Offline tests use the committed ``tests/data/json/2024_03_20_8`` folder
(see its README); network tests use the GIN ``CS_JSON`` sets.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clampsuite.loader import JSONLoader, LegacyCuration, ScanImageLoader
from clampsuite.manager.exp_manager import ExpManager

FOLDER = Path(__file__).parents[1] / "data" / "json" / "2024_03_20_8"
ACQ_343 = FOLDER / "2024_03_20_8_AD0_343.json"
ACQ_344 = FOLDER / "2024_03_20_8_AD0_344.json"
XLSX = FOLDER / "2024_03_20_8.xlsx"


def loader() -> JSONLoader:
    return JSONLoader(callback_func=lambda x: None)


@pytest.fixture(scope="module")
def imported() -> tuple[JSONLoader, dict]:
    json_loader = loader()
    epochs = json_loader.load_files([ACQ_343, ACQ_344])
    return json_loader, epochs


def xlsx_event_times(xlsx: Path, acq_number: int) -> list[float]:
    """Sorted ``Event time (ms)`` of one acquisition in the old results.

    The old ``Raw data`` sheet does not list events in time order.
    """
    raw = pd.read_excel(xlsx, sheet_name="Raw data")
    times = raw.loc[raw["Acquisition"] == acq_number, "Event time (ms)"]
    return sorted(round(float(i), 1) for i in times)


def test_load_files_groups_epochs(imported):
    _, epochs = imported
    assert list(epochs) == [8]
    assert sorted(epochs[8]) == [343, 344]


def test_acquisition_metadata(imported):
    _, epochs = imported
    acq = epochs[8][344]
    assert acq.name == "AD0_344"
    assert acq.epoch == 8
    assert acq.fs == 10000
    assert acq.units == "pA"
    assert acq.array.size == 103000
    assert acq.gain == 1.0
    assert acq.offset == 0.0
    assert acq.pulse_amp == 0.0
    assert acq.pulse_start_index == 0
    assert acq.pulse_end_index == 103000
    assert acq.acq_type == "step"
    assert acq.rc_amp == -1.0
    # Cycles follow the shared numbering (the JSON stores 0 for both).
    assert [epochs[8][343].cycle, acq.cycle] == [1, 2]


def test_acquisition_is_the_stretch_the_old_analysis_used(imported):
    """``acquisition`` ends where the old filtered trace ended, so saved
    event positions index it directly; the raw data is not altered."""
    _, epochs = imported
    saved = json.loads(ACQ_344.read_text())
    acq = epochs[8][344]
    assert acq.acquisition.size == len(saved["final_array"]) == 100000
    np.testing.assert_array_equal(acq.array, saved["array"])


def test_rejected_acquisition_from_yaml(imported):
    """AD0_343 says ``accepted: true`` in its JSON but is listed under
    ``Deleted acqs`` in the YAML; it is loaded and flagged rejected."""
    json_loader, epochs = imported
    assert json.loads(ACQ_343.read_text())["accepted"] is True
    assert 343 in epochs[8]
    assert json_loader.curation[343].accepted is False
    assert json_loader.curation[344].accepted is True


def test_kept_events_match_xlsx(imported):
    """The kept events' peaks are the events in the old results sheet."""
    json_loader, epochs = imported
    curation = json_loader.curation[344]
    assert curation.analysis == "mini"
    assert curation.event_positions is not None
    assert curation.event_peaks is not None
    assert curation.event_positions.size == curation.event_peaks.size == 15
    assert curation.deleted_event_count == 5
    s_r_c = epochs[8][344].s_r_c
    times = sorted(round(float(i) / s_r_c, 1) for i in curation.event_peaks)
    assert times == xlsx_event_times(XLSX, 344)
    # Detection positions precede their peaks, inside the acquisition.
    assert np.all(curation.event_positions < curation.event_peaks)
    assert curation.event_peaks.max() < epochs[8][344].acquisition.size


def test_rejected_acquisition_has_no_rows_in_xlsx(imported):
    json_loader, _ = imported
    assert json_loader.curation[343].event_positions.size == 19
    assert xlsx_event_times(XLSX, 343) == []


def test_without_yaml_the_json_flag_decides(tmp_path):
    shutil.copy(ACQ_343, tmp_path / ACQ_343.name)
    data = json.loads(ACQ_344.read_text())
    data["accepted"] = False
    (tmp_path / ACQ_344.name).write_text(json.dumps(data))
    json_loader = loader()
    json_loader.load_files(sorted(tmp_path.glob("*.json")))
    assert json_loader.curation[343].accepted is True
    assert json_loader.curation[344].accepted is False


@pytest.mark.parametrize(
    "yaml_text", ["Deleted acqs: {}\n", "Acq_number: 344\n", "- not a dict\n", ""]
)
def test_yaml_without_deleted_acqs_rejects_nothing(tmp_path, yaml_text):
    shutil.copy(ACQ_343, tmp_path / ACQ_343.name)
    (tmp_path / "settings.yaml").write_text(yaml_text)
    json_loader = loader()
    json_loader.load_files([tmp_path / ACQ_343.name])
    assert json_loader.curation[343].accepted is True


def test_deleted_acqs_is_per_analysis(tmp_path):
    (tmp_path / "a.yaml").write_text("Deleted acqs:\n  mini: [1, 2]\n  oepsc: []\n")
    (tmp_path / "b.yaml").write_text("Deleted acqs:\n  mini: [3]\n")
    deleted = JSONLoader.deleted_acqs(tmp_path)
    assert deleted["mini"] == {1, 2, 3}
    assert deleted["oepsc"] == set()
    assert deleted["current_clamp"] == set()


def test_non_mini_files_carry_no_events():
    curation = JSONLoader.to_curation(
        {"analysis": "current_clamp", "accepted": True}, rejected=False
    )
    assert curation == LegacyCuration(analysis="current_clamp", accepted=True)


def test_callback_reports_progress():
    messages: list[str] = []
    JSONLoader(callback_func=messages.append).load_files([ACQ_344])
    assert messages == ["Loaded 1 of 1"]


def test_exp_manager_loads_json_folder():
    exp = ExpManager()
    exp.set_callback(lambda x: None)
    exp.load_acqs([ACQ_343, ACQ_344])
    assert isinstance(exp.loader, JSONLoader)
    assert sorted(exp.epochs[8]) == [343, 344]
    assert exp.epochs[8][344].acquisition.size == 100000


def test_json_matches_scanimage_for_the_same_recordings(
    current_clamp_data_json, current_clamp_data_scanimage
):
    """The msn_current_clamp JSONs were saved from the same .mat files: the
    imported acquisitions equal what the ScanImage loader reads."""
    json_epochs = loader().load_files(current_clamp_data_json)
    mat_epochs = ScanImageLoader(callback_func=lambda x: None).load_files(
        current_clamp_data_scanimage
    )
    assert sorted(json_epochs) == sorted(mat_epochs)
    for epoch, mat_acqs in mat_epochs.items():
        assert sorted(json_epochs[epoch]) == sorted(mat_acqs)
        for number, mat in mat_acqs.items():
            acq = json_epochs[epoch][number]
            np.testing.assert_array_equal(acq.array, mat.array)
            assert acq.name == mat.name
            assert acq.fs == mat.fs
            assert acq.time_stamp == mat.time_stamp
            assert acq.cycle == mat.cycle
            assert acq.pulse_pattern == mat.pulse_pattern
            assert acq.acq_type == mat.acq_type
            assert acq.units == "mV"
            assert (acq.rc_check_pulse_start_index, acq.rc_check_pulse_end_index) == (
                mat.rc_check_pulse_start_index,
                mat.rc_check_pulse_end_index,
            )
            assert len(acq.pulse_segments) == len(mat.pulse_segments)
            for left, right in zip(acq.pulse_segments, mat.pulse_segments):
                assert left.start == pytest.approx(right.start)
                assert left.duration == pytest.approx(right.duration)
                assert (left.amp, left.seg_type) == (right.amp, right.seg_type)


def test_msn_epsc_events_match_xlsx(msn_epsc_data_json):
    """Every kept event of the 10 GIN acquisitions is in the old results.

    The YAML and xlsx describe the full experiment (AD0_31-60); only the
    rows of the acquisitions on GIN are compared.
    """
    json_files, _, xlsx = msn_epsc_data_json
    json_loader = loader()
    epochs = json_loader.load_files(json_files)
    assert list(epochs) == [2]
    assert sorted(epochs[2]) == list(range(44, 54))
    total = 0
    for number, acq in epochs[2].items():
        curation = json_loader.curation[number]
        assert curation.accepted is True
        assert curation.event_peaks is not None
        times = sorted(round(float(i) / acq.s_r_c, 1) for i in curation.event_peaks)
        assert times == xlsx_event_times(xlsx, number)
        total += curation.event_peaks.size
    assert total == 32
    assert sum(json_loader.curation[i].deleted_event_count or 0 for i in epochs[2]) == 1
