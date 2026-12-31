.. _ramp_methods:

Current ramp methods
======================
Current ramps are analyzed separately from current steps, because a ramp has no single
current. ``ExpManager`` sends every acquisition whose first pulse is a ramp to the ``ramp``
analysis and all others to the ``current_clamp`` analysis, so both can be used on the same
epoch.

.. code-block:: python

    from clampsuite.analysis.current_clamp.epoch import CurrentClampConfig
    from clampsuite.analysis.ramp.epoch import RampConfig
    from clampsuite.manager import ExpManager

    exp = ExpManager()
    exp.load_acqs(files)
    exp.add_analyses([CurrentClampConfig(), RampConfig()])
    exp.analyze()
    ramp_tables = exp.get_all_data()["ramp"]

Rheobase
~~~~~~~~~
The current at the threshold of the first spike. The current is calculated from the level
before the ramp, which is not always 0 pA, and the level at its end. The value is only a
rheobase when the ramp starts well below threshold.

The epoch table averages the first acquisition with spikes of each cycle. All values in
the epoch table come from these acquisitions, or from all acquisitions when none has spikes.

Firing rate
~~~~~~~~~~~~
Each interval between two spikes gives a rate (1 / interval) at the current in the middle of
the interval. This is not the same as the F-I curve of current steps, because the cell adapts
during the ramp.

I-V curve and resistance
~~~~~~~~~~~~~~~~~~~~~~~~~
The I-V curve is the voltage against the current from the start of the ramp to the first
spike. The table has the means of 1 ms bins.

The resistance is the slope of a line through a part of this curve. Neurons become nonlinear
close to threshold, so the default is the first half of the current between the start of the
ramp and the first spike. To compare cells over the same currents, set ``iv_start`` and
``iv_end`` in pA. The table contains the range that was used, because a spike can end it
early. The resistance has no meaning when the cell spikes right after the start of the ramp.

Ramp speed, time constant and lag
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The speed of a ramp affects the results, so the speed (pA/s), the membrane time constant (ms)
and the lag (pA) are reported. The results are not corrected for them.

**Fast ramps.** A part of the injected current charges the membrane instead of crossing it, so
the voltage lags behind the current. In the steady, linear part of the ramp this part is

.. math:: lag = |speed| \times \tau

and rheobase is too high by about as much. With a time constant of 15 ms, a ramp from 0 to
300 pA in 3700 ms (81 pA/s) lags by 1.2 pA. The same ramp in 100 ms (3000 pA/s) lags by 45 pA.
The lag is an estimate for the part below threshold: the voltage accelerates close to
threshold and the relation no longer holds.

**Slow ramps.** The spike threshold can depend on how fast the voltage approaches it: it is
higher after a slow depolarization. Inactivation of sodium channels and slowly activating
potassium channels can explain this [1]_. A long ramp also gives the recording more time to
drift.

There is no recommended speed. Use the same ramp for all cells that you compare.

The time constant is fitted to the decay after the ramp (up to ``tau_window``, 200 ms by
default). After a ramp with spikes it can be too low, and the lag with it, probably because
conductances are still open. It is empty (NaN) when a spike follows the ramp, when the trace
ends too early or when the fit fails.

.. [1] Platkiewicz J, Brette R (2011). Impact of Fast Sodium Channel Inactivation on Spike
   Threshold Dynamics and Synaptic Integration. PLoS Computational Biology 7(5): e1001129.
