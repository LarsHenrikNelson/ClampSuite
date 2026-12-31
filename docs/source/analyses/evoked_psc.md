---
file_format: mystnb
kernelspec:
  name: python3
---

# Evoked PSCs

The `evoked_psc` analysis measures the postsynaptic current after every stimulus of a voltage-clamp
recording: single pulses, paired pulses and trains, with optical or electrical stimulation. For each
response it gives the amplitude, latency, rise, decay and charge, whether it is a failure, and its
ratio to the first response.

## Example

The recordings have two pulses. In epoch 1 they are 100 ms apart, in epoch 2 they are 200 ms apart.

```{code-cell} ipython3
:tags: [remove-output]

from clampsuite import ExpManager, sample_data
from clampsuite.analysis.evoked.acq import EvokedPSCAcquisitionConfig
from clampsuite.analysis.evoked.epoch import EvokedPSCConfig

exp = ExpManager()
exp.load_acqs(sample_data("paired_pulse"))

settings = EvokedPSCAcquisitionConfig(direction="negative")
exp.add_analyses([EvokedPSCConfig(acquisition_config=settings)])
exp.analyze()
```

Look at the traces before you use the numbers. The analysis returns the peaks, the decay fits and the
level from which each response is measured:

```{code-cell} ipython3
import matplotlib.pyplot as plt

acq = exp.analysis["evoked_psc"][1].accepted_acquisitions()[5]

fig, ax = plt.subplots()
ax.plot(*acq.acquisition(), color="0.6", linewidth=0.8)
ax.plot(*acq.tail(), color="C0", linewidth=1, label="Measured from")
for i, fit in enumerate(acq.decay_fits()):
    label = "Decay fit" if i == 0 else None
    ax.plot(*fit, color="C3", linewidth=1.5, label=label)
ax.plot(*acq.peaks(), "o", color="k", markersize=4, label="Peaks")
ax.set(xlabel="Time (ms)", ylabel="Current (pA)", xlim=(980, 1200))
ax.legend()
plt.show()
```

The table of the epoch has one row per pulse, averaged over the acquisitions. It has many columns, so
it is turned on its side here with `.T`:

```{code-cell} ipython3
tables = exp.get_all_data()["evoked_psc"]
tables[1]["Epoch Parameters"].round(2).T
```

The paired-pulse ratio is the `Amplitude Ratio` of the second pulse. To compare both intervals, put
the tables of the epochs together:

```{code-cell} ipython3
import pandas as pd

epochs = pd.concat(
    [t["Epoch Parameters"].assign(Epoch=epoch) for epoch, t in tables.items()]
)
second = epochs[epochs["Pulse"] == 2].set_index("Epoch")
second[
    ["Time After First Pulse (ms)", "Amplitude (pA)", "Amplitude Ratio"]
].round(2)
```

The values of every acquisition are in `Pulse Parameters` and `Acq Parameters`:

```{code-cell} ipython3
tables[1]["Acq Parameters"].round(2)
```

### NMDA currents after AMPA currents

At a holding potential of +40 mV, the first part of the current also comes from AMPA receptors.
Measure the mean of a later window instead of the peak. These recordings have inward currents
(acquisitions 1 to 5) and outward currents (6 to 10), with one pulse at 1000 ms:

```{code-cell} ipython3
:tags: [remove-output]

exp = ExpManager()
exp.load_acqs(sample_data("msn_oepsc"))

peak = EvokedPSCAcquisitionConfig(direction="negative")
late = EvokedPSCAcquisitionConfig(
    direction="positive", peak_statistic="mean", peak_window=(45, 55)
)
exp.add_analyses([EvokedPSCConfig(acquisition_config=peak)])
exp.analyze()
for number in range(6, 11):
    exp.analyze_acquisition("evoked_psc", number, late)
```

```{code-cell} ipython3
fig, ax = plt.subplots()
for number, acq in exp.analysis["evoked_psc"][1].accepted_acquisitions().items():
    time, current = acq.acquisition()
    baseline = current[time < 1000].mean()
    color = "C0" if number < 6 else "C1"
    ax.plot(time, current - baseline, color=color, linewidth=0.8)
ax.axvspan(1045, 1055, color="0.85")
ax.set(xlabel="Time (ms)", ylabel="Current (pA)", xlim=(950, 1400))
plt.show()
```

Directions are averaged separately, so the epoch table has one row for each:

```{code-cell} ipython3
table = exp.get_all_data()["evoked_psc"][1]["Epoch Parameters"]
table[["Direction", "Acquisitions", "Amplitude (pA)", "Peak (ms)"]].round(1)
```

## How it works

### Stimulus times

The first of these that exists is used:

1. `pulse_starts` in the settings, in ms.
2. The pulses on the digital outputs, for `.abf` files. When several outputs have pulses, for example
   a camera and a light, choose one with `digital_channel`.
3. The command pulses of the recording.

The command pulses of an `.abf` file belong to the amplifier. Set `pulse_starts` when the stimulator
was triggered in a way that the file does not contain. The analysis stops with an error when an
acquisition has no pulses.

### Stimulus artifacts

The time in `artifact_window` after each pulse is ignored. It should cover the artifact but end before
the response starts. It can be 0 without an artifact. A low-pass filter spreads the artifact in time,
so filtered recordings need a longer window. When the window hides the start of the response, the
latency and the rise are empty (NaN), because the hidden part is unknown.

### Overlapping responses

A response can start before the previous one has ended. Measured from the baseline, it would include
what is left of the earlier response. It is therefore measured above the level that the earlier
responses would have had without the new pulse:

1. The decay from the last peak to the next pulse is fitted. This is the sum of all earlier responses,
   so errors do not add up along a train.
2. The fit is continued below the new response and subtracted from it. The table has its level at the
   peak as `Tail (pA)`.

This was tested on recordings with one pulse, by predicting the current after a second pulse that never
happened. The table has the error over the next 30 ms, for inward currents:

| Time after the first pulse | Continued decay | Level before the pulse |
|---|---|---|
| 20 ms | 46 pA | 242 pA |
| 33 ms | 29 pA | 65 pA |
| 50 ms | 12 pA | 17 pA |
| 100 ms and later | equal | equal |

The fit has two exponentials, or one when less than two decay time constants are visible before the
pulse. When the response has not dropped to 80 % of its peak by the next pulse, the decay is unknown
and its last level is used. Failures are skipped: the decay of the last real response continues.

`subtract_tail=False` turns this off and measures every response from the baseline.

### Failures

A response is a failure when its amplitude is not above `failure_threshold` standard deviations of the
baseline noise. Failures only have an amplitude, a charge and a peak time.

### Ratios

`Amplitude Ratio` in the epoch table is the ratio of the mean amplitudes. It is not the mean of the
ratios, which is too high when amplitudes vary.

## Settings

Settings of {class}`~clampsuite.analysis.evoked.acq.EvokedPSCAcquisitionConfig`. All times are in ms.

| Setting | Default | Meaning |
|---|---|---|
| `pulse_starts` | `None` | Start of every pulse. `None` takes them from the file. |
| `digital_channel` | `None` | Digital output that triggers the stimulus. |
| `direction` | `"auto"` | `"negative"` for inward and `"positive"` for outward currents. `"auto"` uses the largest deflection of each acquisition. Set it when some acquisitions can have no response. |
| `baseline_window` | 50 | Length of the baseline before the first pulse. |
| `artifact_window` | 1 | Time after each pulse that is ignored. |
| `peak_window` | (0, 100) | Start and end of the peak search after each pulse. It always stops at the next pulse. |
| `peak_statistic` | `"max"` | `"max"` finds the peak. `"mean"` and `"median"` use the whole `peak_window`. |
| `peak_average` | 0.5 | Length around the peak that is averaged. |
| `failure_threshold` | 4 | Smallest amplitude of a response, in standard deviations of the baseline noise. |
| `subtract_tail` | `True` | Measure each response above the decay of the earlier ones. |
| `charge_window` | `None` | Time after each pulse that is integrated. `None` uses the shortest time between two pulses, or the rest of the trace when there is only one. |
| `curve_fit_decay` | 1 | Number of exponentials of the decay fit, 0 for no fit. |

## Tables

Amplitudes, charges and rise rates are positive in the direction of the response. Values that cannot
be measured are NaN.

### Pulse Parameters

One row per pulse and acquisition.

| Column | Meaning |
|---|---|
| `Pulse`, `Pulse Start (ms)`, `Time After First Pulse (ms)` | Number and time of the pulse. |
| `Direction` | `negative` or `positive`. |
| `Failure` | Whether the response is a failure. |
| `Amplitude (pA)` | Peak above the decay of the earlier responses. |
| `Amplitude Ratio` | Amplitude divided by that of the first pulse. NaN when the first is a failure. |
| `Tail (pA)` | Decay of the earlier responses at the peak. |
| `Peak (ms)` | Time of the peak in the recording, or the middle of the window for a mean or median. |
| `Latency (ms)` | Time from the pulse to the onset. The onset is where a line through 20 and 80 % of the rise crosses zero. |
| `Rise Time 20 80 (ms)`, `Rise Rate (pA/ms)` | Time and slope between 20 and 80 % of the amplitude. |
| `Charge (fC)` | Integral of the response over `charge_window`. |
| `Est Tau (ms)` | Time from the peak until the response has dropped to 1/e (37 %) of its amplitude. No fit. |
| `Decay Tau (ms)` | Time constant of the decay fit. For two exponentials the mean of both, weighted by their amplitudes. |
| `Decay Tau Fast (ms)`, `Decay Tau Slow (ms)`, `Decay Fraction Fast` | The two time constants and the fraction of the amplitude with the fast one. Only for two exponentials. |
| `Decay r2` | R squared of the decay fit. |

### Acq Parameters

One row per acquisition: the baseline, the standard deviation of the noise, the number of pulses and
failures, the amplitude after the first pulse and the paired-pulse ratio (second divided by first).

### Epoch Parameters

One row per pulse, with the averages over the acquisitions. Acquisitions with a different direction or
different times between their pulses are averaged separately. The columns are those of
`Pulse Parameters`, except:

| Column | Meaning |
|---|---|
| `Acquisitions` | Number of acquisitions. |
| `Failure Rate` | Fraction of the acquisitions with a failure. |
| `Amplitude (pA)`, `Charge (fC)` | Averages that include failures. All other averages only include responses. |
| `Amplitude Ratio` | Ratio of the mean amplitudes. |
| `Latency SD (ms)` | Standard deviation of the latency (jitter). |

## Limits

- A pulse before the previous response has reached its peak cannot be separated from it.
- The slow time constant of a fit cannot be longer than the fitted part of the decay. A value at that
  limit was not resolved.
- Results cannot be edited by hand. Leave out an acquisition with
  {meth}`ExpManager.reject <clampsuite.manager.exp_manager.ExpManager.reject>`.
