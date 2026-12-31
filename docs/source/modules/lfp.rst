.. _lfp:

Evoked LFPs
============
The ``lfp`` analysis measures evoked field potentials in slices. The response to each stimulus is a
small fiber volley followed by a larger field potential. Both must be negative; positive responses are
not found.

.. code-block:: python

    from pathlib import Path

    from clampsuite import ExpManager
    from clampsuite.analysis.lfp.epoch import LFPConfig
    from clampsuite.preprocess.filter import FIRFilter

    exp = ExpManager()
    exp.load_acqs(sorted(Path("path/to/recordings").glob("*.mat")))
    exp.add_preprocessor(FIRFilter(order=301, low_pass=300, low_width=100))
    exp.add_analyses([LFPConfig()])
    exp.analyze()
    tables = exp.get_all_data()["lfp"][1]  # epoch 1

**Low-pass filter first**, for example at 300 Hz as above. Without a filter, noise on the rise of the
field potential is often taken for a fiber volley, and many slopes cannot be measured.

What is measured
~~~~~~~~~~~~~~~~~
All levels are relative to the mean of the baseline before the first pulse.

1. **Field potential:** the minimum of ``field_potential_window``.
2. **Fiber volley:** the first dip before the field potential that is wide enough and above the noise.
   After a low-pass filter the volley is often only a shoulder on the start of the field potential.
   When there is no dip, but the signal is still falling at the end of the search window, the mean of
   the window is used. ``Fiber Volley Is Mean`` marks these.
3. **Slope:** a line through the samples between 10 and 90 % of the amplitude, counted from the start
   of the field potential (after the fiber volley) to its peak.

A field potential or fiber volley that is not above the noise is "not found" and its values are NaN.
Fiber volleys and slopes are only measured when there is a field potential.

The stimulus times are found in the same way as for :doc:`evoked PSCs </modules/evoked_psc>`.

Settings
~~~~~~~~~
All times are in ms. The default search times come from optically evoked responses. Check them on your
own recordings, above all with electrical stimulation.

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Setting
     - Default
     - Meaning
   * - ``pulse_starts``, ``digital_channel``
     - ``None``
     - Stimulus times, see :doc:`evoked PSCs </modules/evoked_psc>`.
   * - ``baseline_window``
     - 50
     - Length of the baseline before the first pulse.
   * - ``artifact_window``
     - 0.5
     - Time after each pulse that is ignored. It must end before the fiber volley, which can start less
       than 1 ms after an electrical stimulus.
   * - ``field_potential_window``
     - (4.4, 20)
     - Start and end of the field potential search after each pulse. It always stops at the next pulse.
   * - ``fiber_volley_window``
     - (0.9, 49)
     - Earliest start and latest end of the fiber volley search.
   * - ``fiber_volley_gap``
     - 4
     - The fiber volley search ends this long before the field potential.
   * - ``early_field_potential``, ``early_fiber_volley_gap``
     - 7.4, 2
     - Field potentials that peak before ``early_field_potential`` use ``early_fiber_volley_gap``
       instead of ``fiber_volley_gap``.
   * - ``min_width``
     - 0.5
     - Shortest dip or bump, at half height.
   * - ``slope_delay``
     - 1
     - Start of the field potential after the fiber volley when there is no bump between them.
   * - ``field_potential_threshold``, ``fiber_volley_threshold``
     - 4, 3
     - A response is found when it is larger than this many standard deviations of the baseline noise.

Tables
~~~~~~~
Amplitudes and slopes are negative, like the responses.

**Pulse Parameters** has one row per pulse and acquisition.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Column
     - Meaning
   * - ``Pulse``, ``Pulse Start (ms)``, ``Time After First Pulse (ms)``
     - Number and time of the pulse.
   * - ``Fiber Volley Found``, ``Field Potential Found``
     - Whether they are above the noise.
   * - ``Fiber Volley Is Mean``
     - The volley has no dip of its own. Its amplitude is the mean of the search window and its time is
       the middle of the window.
   * - ``Fiber Volley (mV)``, ``Field Potential (mV)``
     - Amplitudes from the baseline.
   * - ``... Peak (ms)``, ``... Time To Peak (ms)``
     - Time in the recording and time after the pulse.
   * - ``Slope (mV/ms)``
     - Slope of the field potential.
   * - ``Field Potential Ratio``, ``Slope Ratio``
     - Divided by the value of the first pulse.
   * - ``Slope Per Fiber Volley``
     - Slope divided by the fiber volley amplitude (1/ms).

**Acq Parameters** has one row per acquisition: the baseline, the standard deviation of the noise, how
many responses were found, the values of the first pulse, and the paired pulse ratios of the field
potential and of the slope.

**Epoch Parameters** has one row per pulse with the averages over the acquisitions. Acquisitions with
different times between their pulses are averaged separately. The averages only include what was found;
the ``Found`` columns are the fraction of the acquisitions. Ratios are ratios of the means.

Limits
~~~~~~~
* A field potential without any fiber volley can still get a small one when ``Fiber Volley Is Mean`` is
  true. Compare it with the noise before you use it.
* Later pulses are measured from the baseline before the first pulse. A field potential that has not
  ended by the next pulse is not subtracted.
* The analysis was tested on real optically evoked recordings. Electrical artifacts were only tested on
  simulated ones.
* Results cannot be edited by hand. Leave out an acquisition with ``ExpManager.reject``.
