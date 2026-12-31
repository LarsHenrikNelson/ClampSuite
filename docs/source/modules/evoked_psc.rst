.. _evoked_psc:

Evoked PSCs
============
The ``evoked_psc`` analysis measures the postsynaptic current after every stimulus of a voltage
clamp recording: single pulses, paired pulses and trains, with optical or electrical stimulation.

.. code-block:: python

    from pathlib import Path

    from clampsuite import ExpManager
    from clampsuite.analysis.evoked.acq import EvokedPSCAcquisitionConfig
    from clampsuite.analysis.evoked.epoch import EvokedPSCConfig

    exp = ExpManager()
    exp.load_acqs(sorted(Path("path/to/recordings").glob("*.abf")))
    settings = EvokedPSCAcquisitionConfig(direction="negative", artifact_window=1.5)
    exp.add_analyses([EvokedPSCConfig(acquisition_config=settings)])
    exp.analyze()
    tables = exp.get_all_data()["evoked_psc"][1]  # epoch 1

Stimulus times
~~~~~~~~~~~~~~~
The first of these that exists is used:

1. ``pulse_starts`` in the settings, in ms.
2. The pulses on the digital outputs, for ABF files. When several outputs have pulses, for example
   a camera and a light, choose one with ``digital_channel``.
3. The command pulses of the recording.

The command pulses of an ABF file belong to the amplifier. Set ``pulse_starts`` when the stimulator
was triggered in a way that the file does not contain. The analysis stops with an error when an
acquisition has no pulses.

Settings
~~~~~~~~~
All times are in ms.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Setting
     - Default
     - Meaning
   * - ``pulse_starts``
     - ``None``
     - Start of every pulse. ``None`` takes them from the file.
   * - ``digital_channel``
     - ``None``
     - Digital output that triggers the stimulus.
   * - ``direction``
     - ``"auto"``
     - ``"negative"`` for inward and ``"positive"`` for outward currents. ``"auto"`` uses the
       largest deflection of each acquisition. Set it when some acquisitions can have no response.
   * - ``baseline_window``
     - 50
     - Length of the baseline before the first pulse.
   * - ``artifact_window``
     - 1
     - Time after each pulse that is ignored.
   * - ``peak_window``
     - (0, 100)
     - Start and end of the peak search after each pulse. It always stops at the next pulse.
   * - ``peak_statistic``
     - ``"max"``
     - ``"max"`` finds the peak. ``"mean"`` and ``"median"`` use the whole ``peak_window``.
   * - ``peak_average``
     - 0.5
     - Length around the peak that is averaged.
   * - ``failure_threshold``
     - 4
     - A response is a failure when its amplitude is not above this many standard deviations of the
       baseline noise.
   * - ``subtract_tail``
     - ``True``
     - Measure each response above the decay of the earlier ones. ``False`` measures it above the
       baseline.
   * - ``charge_window``
     - ``None``
     - Time after each pulse that is integrated. ``None`` uses the shortest time between two pulses,
       or the rest of the trace when there is only one.
   * - ``curve_fit_decay``
     - 1
     - Number of exponentials of the decay fit, 0 for no fit.

**Stimulus artifacts.** Set ``artifact_window`` so that it covers the artifact but ends before the
response starts. It can be 0 without an artifact. A low-pass filter spreads the artifact in time, so
filtered recordings need a longer window. When the window hides the start of the response, the latency
and the rise are empty (NaN).

**NMDA currents after AMPA currents.** At +40 mV the first part of the current also comes from AMPA
receptors. Measure the mean of a later window instead of the peak, for example with
``peak_statistic="mean"`` and ``peak_window=(45, 55)``.

Overlapping responses
~~~~~~~~~~~~~~~~~~~~~~
A response can start before the previous one has ended. Its amplitude is then measured above the
level that the earlier responses would have had without the new pulse, not above the baseline:

1. The decay from the last peak to the next pulse is fitted. This is the sum of all earlier responses,
   so errors do not add up along a train.
2. The fit is continued below the new response and subtracted from it. The table has its level at the
   peak as ``Tail (pA)``.

The fit has two exponentials, or one when less than two decay time constants are visible before the
pulse. When the response has not dropped to 80 % of its peak by the next pulse, the decay is unknown
and its last level is used. Failures are skipped: the decay of the last real response continues.

Tables
~~~~~~~
Amplitudes, charges and rise rates are positive in the direction of the response. Values that cannot
be measured are NaN.

**Pulse Parameters** has one row per pulse and acquisition.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Column
     - Meaning
   * - ``Pulse``, ``Pulse Start (ms)``, ``Time After First Pulse (ms)``
     - Number and time of the pulse.
   * - ``Direction``
     - ``negative`` or ``positive``.
   * - ``Failure``
     - Whether the response is a failure. Failures only have an amplitude, a charge and a peak time.
   * - ``Amplitude (pA)``
     - Peak above the decay of the earlier responses.
   * - ``Amplitude Ratio``
     - Amplitude divided by that of the first pulse. NaN when the first is a failure.
   * - ``Tail (pA)``
     - Decay of the earlier responses at the peak.
   * - ``Peak (ms)``
     - Time of the peak in the recording, or the middle of the window for a mean or median.
   * - ``Latency (ms)``
     - Time from the pulse to the onset. The onset is where a line through 20 and 80 % of the rise
       crosses zero.
   * - ``Rise Time 20 80 (ms)``, ``Rise Rate (pA/ms)``
     - Time and slope between 20 and 80 % of the amplitude.
   * - ``Charge (fC)``
     - Integral of the response over ``charge_window``.
   * - ``Est Tau (ms)``
     - Time from the peak until the response has dropped to 1/e (37 %) of its amplitude. No fit.
   * - ``Decay Tau (ms)``
     - Time constant of the decay fit. For two exponentials the mean of both, weighted by their
       amplitudes.
   * - ``Decay Tau Fast (ms)``, ``Decay Tau Slow (ms)``, ``Decay Fraction Fast``
     - The two time constants and the fraction of the amplitude with the fast one. Only for two
       exponentials.
   * - ``Decay r2``
     - R squared of the decay fit.

**Acq Parameters** has one row per acquisition: the baseline, the standard deviation of the noise, the
number of pulses and failures, the amplitude after the first pulse and the paired pulse ratio (second
divided by first).

**Epoch Parameters** has one row per pulse with the averages over the acquisitions. Acquisitions with a
different direction or different times between their pulses are averaged separately.

* ``Amplitude (pA)`` and ``Charge (fC)`` include failures. Latencies, rises and decays only exist for
  responses.
* ``Failure Rate`` is the fraction of the acquisitions with a failure.
* ``Amplitude Ratio`` is the ratio of the mean amplitudes. It is not the mean of the ratios, which is
  too high when amplitudes vary.
* ``Latency SD (ms)`` is the standard deviation of the latency (jitter).

Limits
~~~~~~~
* A pulse before the previous response has reached its peak cannot be separated from it.
* The slow time constant of a fit cannot be longer than the fitted part of the decay. A value at that
  limit was not resolved.
* Results cannot be edited by hand. Leave out an acquisition with ``ExpManager.reject``.
