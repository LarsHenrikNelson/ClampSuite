from pathlib import Path

import pytest

from clampsuite.loader import ScanImageLoader
from tests.data_downloads import (
    SCANIMAGE_DATA_URL,
    URLS,
    download_test_acquisitions,
)

FIXTURES = [
    "current_clamp_data_scanimage",
    "msn_mepsc_data_scanimage",
    "oepsc_data_scanimage",
    "olfp_data_scanimage",
    "paired_pulse_data_scanimage",
]


def loader() -> ScanImageLoader:
    return ScanImageLoader(callback_func=lambda x: None)


def test_current_clamp_segments(current_clamp_data_scanimage):
    acq = loader().load_scanimage_file(current_clamp_data_scanimage[0])
    assert acq.num_pulses == 1
    baseline, pulse, tail = acq.pulse_segments
    assert (baseline.start, baseline.duration, baseline.amp) == (0.0, 300.0, 0.0)
    assert (pulse.start, pulse.duration, pulse.amp) == (300.0, 700.0, -100.0)
    assert (tail.start, tail.duration, tail.amp) == (1000.0, 1000.0, 0.0)
    assert all(i.seg_type == "step" for i in acq.pulse_segments)
    assert acq.acq_type == "step"


def test_current_clamp_pulse_indices(current_clamp_data_scanimage):
    acq = loader().load_scanimage_file(current_clamp_data_scanimage[0])
    assert acq.pulse_indices(1) == (3000, 10000)
    assert acq.pulse_start_index == 3000
    assert acq.pulse_end_index == 10000


def test_current_clamp_positive_pulse(current_clamp_data_scanimage):
    acq = loader().load_scanimage_file(current_clamp_data_scanimage[-1])
    assert acq.pulse_segments[1].amp == 100.0
    assert acq.pulse_amp == 100.0


def test_paired_pulse_segments(paired_pulse_data_scanimage):
    acq = loader().load_scanimage_file(paired_pulse_data_scanimage[0])
    assert acq.num_pulses == 2
    baseline, pulse1, gap, pulse2, tail = acq.pulse_segments
    assert (baseline.start, baseline.duration, baseline.amp) == (0.0, 1000.0, 0.0)
    assert (pulse1.start, pulse1.duration, pulse1.amp) == (1000.0, 1.0, 5.0)
    assert (gap.start, gap.duration, gap.amp) == (1001.0, 99.0, 0.0)
    assert (pulse2.start, pulse2.duration, pulse2.amp) == (1100.0, 1.0, 5.0)
    assert (tail.start, tail.duration, tail.amp) == (1101.0, 2899.0, 0.0)
    assert acq.pulse_indices(1) == (10000, 10010)
    assert acq.pulse_indices(3) == (11000, 11010)


def test_paired_pulse_isi_variation(paired_pulse_data_scanimage):
    acq = loader().load_scanimage_file(paired_pulse_data_scanimage[-1])
    pulse1, pulse2 = acq.pulse_segments[1], acq.pulse_segments[3]
    assert pulse2.start - pulse1.start == 200.0
    assert acq.pulse_segments[2].duration == 199.0


def test_oepsc_stim_segments(oepsc_data_scanimage):
    acq = loader().load_scanimage_file(oepsc_data_scanimage[0])
    assert acq.num_pulses == 1
    baseline, pulse, tail = acq.pulse_segments
    assert (baseline.start, baseline.duration) == (0.0, 1000.0)
    assert (pulse.start, pulse.duration, pulse.amp) == (1000.0, 1.0, 5.0)
    assert (tail.start, tail.duration) == (1001.0, 2999.0)


def test_olfp_stim_segments(olfp_data_scanimage):
    acq = loader().load_scanimage_file(olfp_data_scanimage[0])
    assert acq.num_pulses == 1
    assert (acq.pulse_segments[1].start, acq.pulse_segments[1].amp) == (1000.0, 5.0)


def test_mini_segments_and_rc_check(msn_mepsc_data_scanimage):
    acq = loader().load_scanimage_file(msn_mepsc_data_scanimage[0])
    assert acq.pulse_amp == 0.0
    assert acq.pulse_start_index == 0
    assert acq.pulse_end_index == 103000
    assert acq.rc_amp == -1.0
    assert acq.rc_check_pulse_start_index == 101000
    assert acq.rc_check_pulse_end_index == 102000
    assert acq.acquisition.size == 101000


@pytest.mark.parametrize(
    ("header", "analog_input", "units"),
    [
        ("currentClamp0=1\rstate.phys.settings.currentClamp1=0\r", "0", "mV"),
        ("currentClamp0=1\rstate.phys.settings.currentClamp1=0\r", 1, "pA"),
        ("no clamp mode", "0", "mV"),
    ],
)
def test_find_units(header, analog_input, units):
    assert loader().find_units(header, analog_input) == units


@pytest.mark.parametrize(
    ("fixture", "units"),
    zip(FIXTURES, ["mV", "pA", "pA", "mV", "pA"], strict=True),
)
def test_units(request, fixture, units):
    """BUG-58: every recording was labelled mV."""
    for path in request.getfixturevalue(fixture):
        assert loader().load_scanimage_file(path).units == units


def test_load_files_epochs_and_cycles(paired_pulse_data_scanimage):
    epochs = loader().load_files(paired_pulse_data_scanimage)
    assert len(epochs) > 0
    for epoch in epochs.values():
        cycles = sorted(acq.cycle for acq in epoch.values())
        assert cycles == list(range(1, len(epoch) + 1))


@pytest.mark.parametrize("fixture", FIXTURES)
def test_segments_are_contiguous(request, fixture):
    files = request.getfixturevalue(fixture)
    for path in files:
        acq = loader().load_scanimage_file(path)
        segments = acq.pulse_segments
        assert len(segments) >= 1
        assert segments[0].start == 0.0
        assert segments[-1].end == pytest.approx(acq.array.size / acq.fs * 1000)
        for left, right in zip(segments, segments[1:]):
            assert left.end == pytest.approx(right.start)
            assert left.duration >= 0
            assert right.duration >= 0


@pytest.mark.network
def test_download_caches_under_home():
    acq_type = "msn_current_clamp"
    prefix = URLS[acq_type][1]
    first = URLS[acq_type][0][0]
    files = download_test_acquisitions(
        parent_url=SCANIMAGE_DATA_URL,
        acq_type=acq_type,
        acq_prefix=prefix,
        acqs=[first, first],
        filetype="mat",
    )
    expected = Path.home() / ".clampsuite" / acq_type / f"{prefix}{first}.mat"
    assert files == [expected]


def test_find_stim_channel(paired_pulse_data_scanimage):
    mat = loader().load_mat(paired_pulse_data_scanimage[0])
    data_string = mat["AD0_1"]["UserData"]["headerString"]
    assert loader().find_stim_pulses(data_string)[0] == "ao2"


def test_stim_pulse_train_info(paired_pulse_data_scanimage):
    mat = loader().load_mat(paired_pulse_data_scanimage[0])
    data_string = mat["AD0_1"]["UserData"]["headerString"]
    num_pulses, isi, pulse_start = loader().find_stim_pulse_data(data_string, "ao2")
    assert (num_pulses, isi, pulse_start) == (2, 100.0, 1000.0)
