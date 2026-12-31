---
file_format: mystnb
kernelspec:
  name: python3
---

# Current ramps

The `ramp` analysis measures the response to a current that rises (or falls) linearly: the rheobase, the
firing rate during the ramp, the I-V curve and the resistance. [Current steps](current_clamp) have their
own analysis, because a ramp has no single current.

## Example

The recordings are from a medium spiny neuron. Epoch 1 has current steps, epoch 2 has four ramps from 0
to 300 pA in 3700 ms. Add both analyses: each only takes the recordings that belong to it, also when
steps and ramps are in the same epoch.

```{code-cell} ipython3
:tags: [remove-output]

from clampsuite import ExpManager, sample_data
from clampsuite.analysis.current_clamp.epoch import CurrentClampConfig
from clampsuite.analysis.ramp.epoch import RampConfig

exp = ExpManager()
exp.load_acqs(sample_data("msn_current_clamp"))
exp.add_analyses([CurrentClampConfig(), RampConfig()])
exp.analyze()

data = exp.get_all_data()
steps = data["current_clamp"][1]
ramps = data["ramp"][2]
```

```{code-cell} ipython3
import matplotlib.pyplot as plt

acq = exp.analysis["ramp"][2].accepted_acquisitions()[53]
time, voltage = acq.acquisition()

fig, (ax, command) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
ax.plot(time, voltage, color="0.6", linewidth=0.6)
ax.plot(*acq.thresholds(), "o", color="C3", markersize=3, label="Threshold")
ax.plot(*acq.tau_fit_curve(), color="C0", label="Decay fit")
ax.set(ylabel="Voltage (mV)")
ax.legend(loc="upper left")
command.plot([0, 300, 4000, 4000, 5000], [0, 0, 300, 0, 0], color="0.3")
command.set(xlabel="Time (ms)", ylabel="Current (pA)")
plt.show()
```

The most important values of every ramp:

```{code-cell} ipython3
columns = [
    "Acq Number",
    "Rheobase (pA)",
    "Threshold (mV)",
    "Resistance (MOhm)",
    "Ramp Speed (pA/s)",
    "Mem Tau (ms)",
    "Lag (pA)",
    "Spike Count",
]
ramps["Acq Parameters"][columns].round(1)
```

### Firing rate

`Firing Rate` has the rate and the current of every interval between two spikes. The plot compares it
to the steps in the same cell:

```{code-cell} ipython3
rates = ramps["Firing Rate"]
acqs = steps["Acq Parameters"]
acqs = acqs[acqs["Pulse Amp (pA)"].between(0, 300)]

fig, ax = plt.subplots()
ax.plot(rates["Current (pA)"], rates["Rate (Hz)"], "o", markersize=3, label="Ramps")
ax.plot(acqs["Pulse Amp (pA)"], acqs["Freq (Hz)"], "s", color="C1", label="Steps")
ax.set(xlabel="Current (pA)", ylabel="Firing rate (Hz)")
ax.legend()
plt.show()
```

### I-V curve

```{code-cell} ipython3
fig, ax = plt.subplots()
for number, curve in ramps["IV Curve"].groupby("Acq Number"):
    ax.plot(curve["Current (pA)"], curve["Voltage (mV)"], linewidth=0.8, label=number)
row = ramps["Acq Parameters"].iloc[0]
current = row[["IV Start (pA)", "IV End (pA)"]].to_numpy(dtype=float)
fit = row["IV Intercept (mV)"] + row["Resistance (MOhm)"] / 1000 * current
ax.plot(current, fit, "--", color="k", label="Fit of 53")
ax.set(xlabel="Current (pA)", ylabel="Voltage (mV)")
ax.legend(title="Acquisition")
plt.show()
```

The curves become steeper towards threshold, so the resistance depends on the range that is fitted.

## How it works

### Rheobase

The current at the threshold of the first spike. The current is calculated from the level before the
ramp, which is not always 0 pA, and the level at its end. The value is only a rheobase when the ramp
starts well below threshold.

Spikes and their thresholds are found as for [current steps](current_clamp.md#finding-spikes).

### Firing rate

Each interval between two spikes gives a rate (1 / interval) at the current in the middle of the
interval. This is not the same as the F-I curve of current steps, because the cell adapts during the
ramp.

### I-V curve and resistance

The I-V curve is the voltage against the current from the start of the ramp to the first spike. The
table has the means of 1 ms bins.

The resistance is the slope of a line through a part of this curve. Neurons become nonlinear close to
threshold, so the default is the first half of the current between the start of the ramp and the first
spike. To compare cells over the same currents, set `iv_start` and `iv_end` in pA. The table contains the
range that was used, because a spike can end it early. The resistance has no meaning when the cell spikes
right after the start of the ramp.

### Ramp speed, time constant and lag

The speed of a ramp affects the results, so the speed (pA/s), the membrane time constant (ms) and the lag
(pA) are reported. The results are not corrected for them.

**Fast ramps.** A part of the injected current charges the membrane instead of crossing it, so the
voltage lags behind the current. In the steady, linear part of the ramp this part is

$$lag = |speed| \times \tau$$

and the rheobase is too high by about as much. With a time constant of 15 ms, a ramp from 0 to 300 pA in
3700 ms (81 pA/s) lags by 1.2 pA. The same ramp in 100 ms (3000 pA/s) lags by 45 pA. The lag is an
estimate for the part below threshold: the voltage accelerates close to threshold and the relation no
longer holds.

**Slow ramps.** The spike threshold can depend on how fast the voltage approaches it: it is higher after
a slow depolarization. Inactivation of sodium channels and slowly activating potassium channels can
explain this [^platkiewicz]. A long ramp also gives the recording more time to drift.

There is no recommended speed. Use the same ramp for all cells that you compare.

**Time constant.** It is fitted to the decay after the ramp. After a ramp with spikes it can be too low,
and the lag with it, probably because conductances are still open. It is empty (NaN) when a spike follows
the ramp, when the trace ends too early or when the fit fails.

## Settings

Settings of {class}`~clampsuite.analysis.ramp.acq.RampAcquisitionConfig`. Pass them to
{class}`~clampsuite.analysis.ramp.epoch.RampConfig` as `acquisition_config`.

| Setting | Default | Meaning |
|---|---|---|
| `min_spike_voltage` | 0 | Voltage in mV that a spike must reach. |
| `threshold_method` | `"piecewise"` | Method for the [spike threshold](current_clamp.md#spike-threshold). |
| `velocity_threshold` | 0 | Smallest dV/dt of a spike in mV/ms. |
| `iv_start`, `iv_end` | `None` | Range of the resistance fit in pA. When both are `None`, the first half of the current up to the first spike is used. When only one is `None`, that side has no limit. |
| `tau_window` | 200 | Longest part of the decay after the ramp that is fitted, in ms. |

## Tables

Values that cannot be measured are NaN.

### Acq Parameters

One row per ramp, with the [spike columns](current_clamp.md#spike-parameters) of its first spike at the
end.

| Column | Meaning |
|---|---|
| `Ramp Start (pA)`, `Ramp End (pA)`, `Ramp Speed (pA/s)` | The ramp. |
| `Baseline (mV)` | Mean voltage before the ramp. |
| `Rheobase (pA)` | Current at the threshold of the first spike. |
| `Mem Tau (ms)`, `Mem Tau r2` | Membrane time constant and R squared of its fit. |
| `Lag (pA)` | Speed times time constant. |
| `Resistance (MOhm)`, `IV Intercept (mV)` | Slope of the I-V curve, and its voltage at 0 pA. |
| `IV Start (pA)`, `IV End (pA)` | Range that was fitted. |
| `Spike Count` | Number of spikes. |
| `Mean Rate (Hz)` | Mean firing rate between the first and the last spike. |
| `Baseline Stability` | Difference in mV between the mean voltage before and after the ramp, without sign. |
| `Rebound Spike`, `Rebound Spike Start (ms)` | Number of spikes after the ramp and the time of the first. |

### Epoch Parameters

One row. The values are averages of the first ramp with spikes of each cycle, so the speed, the time
constant and the lag belong to the ramps that give the rheobase. When no ramp has spikes, all ramps are
averaged. `Acquisitions` and `Spiking Acquisitions` are the number of all ramps and of those with spikes.

### Other tables

- `Spike Parameters`: one row per spike, with the [same columns](current_clamp.md#spike-parameters) as
  for steps. `Current (pA)` is the current at the threshold.
- `Firing Rate`: one row per interval between two spikes, with its time, current and rate.
- `IV Curve`: current and voltage in bins of 1 ms, up to the first spike.

[^platkiewicz]: Platkiewicz J, Brette R (2011). Impact of Fast Sodium Channel Inactivation on Spike
    Threshold Dynamics and Synaptic Integration. PLoS Computational Biology 7(5): e1001129.
