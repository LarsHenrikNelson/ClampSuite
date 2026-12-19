"""functions/template_psc tests (C8b).

Covers ``TemplateParams`` and ``create_template`` — the synthetic PSC
kernel used by the mspsc deconvolution and template matching.

Template geometry at the defaults (amplitude 15, rise_tau 0.3 ms,
decay_tau 5 ms, risepower 0.5, length 30 ms, spacer 1.5 ms, 10 kHz):

- total length 315 samples = int(30 ms * 10) + int(1.5 ms * 10);
- the 15 spacer samples are exactly zero and the kernel onset sample is
  zero as well ((1 - e^0) ** risepower == 0);
- the kernel peaks 0.6 ms after its onset. The Aprime normalization
  leaves the peak slightly below the nominal amplitude (0.989 x for
  risepower 0.5, pinned empirically);
- the sign of the kernel follows the ``amplitude`` argument.
"""

from dataclasses import FrozenInstanceError, asdict

import numpy as np
import pytest

from clampsuite.functions.template_psc import TemplateParams, create_template

FS = 10000.0
S_R_C = FS / 1000
SPACER_SAMPLES = 15


def test_template_params_defaults():
    params = TemplateParams()
    assert params.amplitude == 15
    assert params.rise_tau == 0.3
    assert params.decay_tau == 5
    assert params.risepower == 0.5
    assert params.length == 30
    assert params.spacer == 1.5
    assert params.sample_rate == 10000


def test_template_params_is_frozen():
    params = TemplateParams()
    with pytest.raises(FrozenInstanceError):
        # The frozen violation is the point of the test.
        params.amplitude = 20  # ty: ignore[invalid-assignment]


def test_create_template_default_geometry():
    params = TemplateParams()
    template = create_template(**asdict(params))

    assert template.size == int(params.length * S_R_C) + int(params.spacer * S_R_C)
    assert np.all(template[:SPACER_SAMPLES] == 0)
    # The onset sample is still zero: (1 - e^0) ** risepower == 0.
    assert template[SPACER_SAMPLES] == 0
    assert np.all(template[SPACER_SAMPLES + 1 :] > 0)
    # The kernel decays back towards zero within its length.
    assert abs(template[-1]) < 0.01 * template.max()


def test_create_template_peak_position_and_value():
    template = create_template(**asdict(TemplateParams()))
    onset = int(np.flatnonzero(template)[0])
    peak_index = int(np.argmax(template))

    assert onset == SPACER_SAMPLES + 1  # the onset sample itself is zero
    assert peak_index - onset == 6  # 0.6 ms after the onset
    assert template[peak_index] == pytest.approx(14.83, abs=0.01)


def test_create_template_negative_amplitude_is_negative_going():
    template = create_template(
        amplitude=-20,
        rise_tau=0.3,
        decay_tau=5,
        risepower=0.5,
        length=30,
        spacer=1.5,
        sample_rate=FS,
    )

    assert np.all(template <= 0)
    # The discrete minimum sits one sample past the positive kernel's
    # discrete maximum: the continuous peak (t* ~ 0.67 ms) lies between
    # samples and the rising branch is steeper than the decay.
    assert int(np.argmin(template)) - SPACER_SAMPLES == 7
    assert template.min() == pytest.approx(-19.77, abs=0.01)


def test_create_template_scales_with_sample_rate():
    template = create_template(
        amplitude=15,
        rise_tau=0.3,
        decay_tau=5,
        risepower=0.5,
        length=30,
        spacer=1.5,
        sample_rate=20000,
    )

    assert template.size == int(30 * 20) + int(1.5 * 20)
    # Same shape in time: the peak stays ~2/3 of a ms after the onset.
    peak_after_onset_ms = (int(np.argmax(template)) - int(1.5 * 20)) / 20
    assert peak_after_onset_ms == pytest.approx(0.65, abs=0.01)
    assert template.max() == pytest.approx(15, rel=0.02)


def test_create_template_risepower_moves_the_peak():
    fast = create_template(
        amplitude=15,
        rise_tau=0.3,
        decay_tau=5,
        risepower=0.5,
        length=30,
        spacer=0.0,
        sample_rate=FS,
    )
    slow = create_template(
        amplitude=15,
        rise_tau=0.3,
        decay_tau=5,
        risepower=1.0,
        length=30,
        spacer=0.0,
        sample_rate=FS,
    )

    # A risepower of 1 rises slower than 0.5, so the peak moves later.
    assert int(np.argmax(slow)) > int(np.argmax(fast))


def test_create_template_rejects_rise_tau_below_one_sample():
    with pytest.raises(ValueError, match="rise_tau"):
        create_template(
            amplitude=-20,
            rise_tau=0.05,
            decay_tau=5,
            risepower=0.5,
            length=30,
            spacer=1.5,
            sample_rate=2000,
        )


def test_create_template_rejects_decay_tau_below_one_sample():
    with pytest.raises(ValueError, match="decay_tau"):
        create_template(
            amplitude=-20,
            rise_tau=0.3,
            decay_tau=0.05,
            risepower=0.5,
            length=30,
            spacer=1.5,
            sample_rate=FS,
        )


def test_create_template_rejects_length_below_one_sample():
    with pytest.raises(ValueError, match="length"):
        create_template(
            amplitude=-20,
            rise_tau=0.3,
            decay_tau=5,
            risepower=0.5,
            length=0.05,
            spacer=1.5,
            sample_rate=FS,
        )
