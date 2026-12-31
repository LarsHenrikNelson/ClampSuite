---
file_format: mystnb
kernelspec:
  name: python3
---

# Current steps

The `current_clamp` analysis measures the response to current steps. From steps without spikes it
gives the change in voltage, the voltage sag, the membrane time constant and the membrane resistance.
From steps with spikes it gives the firing rate, the rheobase, the adaptation, and the threshold and
shape of every spike. [Current ramps](ramp) have their own analysis.

## Example

The recordings are from a medium spiny neuron. Epoch 1 has steps of 700 ms from -100 to 400 pA,
repeated four times. Epoch 2 has ramps, which this analysis skips.

```{code-cell} ipython3
:tags: [remove-output]

from clampsuite import ExpManager, sample_data
from clampsuite.analysis.current_clamp.acq import CurrentClampAcquisitionConfig
from clampsuite.analysis.current_clamp.epoch import CurrentClampConfig

exp = ExpManager()
exp.load_acqs(sample_data("msn_current_clamp"))

settings = CurrentClampAcquisitionConfig(fit_mem_tau=1)
exp.add_analyses([CurrentClampConfig(acquisition_config=settings)])
exp.analyze()
tables = exp.get_all_data()["current_clamp"][1]
```

These are the sweeps of the first cycle. A cycle is one run through all currents.

```{code-cell} ipython3
import matplotlib.pyplot as plt

acqs = exp.analysis["current_clamp"][1].accepted_acquisitions()
cycle = [acq for acq in acqs.values() if acq.acq_data.cycle == 1]
colors = plt.colormaps["viridis"]

fig, ax = plt.subplots()
for i, acq in enumerate(cycle):
    label = f"{acq.acq_data.pulse_amp:.0f} pA" if i % 3 == 0 else None
    color = colors(i / len(cycle))
    ax.plot(*acq.acquisition(), color=color, linewidth=0.6, label=label)
ax.set(xlabel="Time (ms)", ylabel="Voltage (mV)", xlim=(200, 1200))
ax.legend(loc="upper right")
plt.show()
```

Check that the spikes, their thresholds and the afterhyperpolarizations (AHP) are where you expect
them:

```{code-cell} ipython3
acq = acqs[10]

fig, ax = plt.subplots()
ax.plot(*acq.acquisition(), color="0.6", linewidth=0.8)
ax.plot(*acq.peaks(), "o", color="k", markersize=4, label="Peak")
ax.plot(*acq.thresholds(), "o", color="C3", markersize=4, label="Threshold")
ax.plot(*acq.ahps(), "o", color="C0", markersize=4, label="AHP")
ax.set(xlabel="Time (ms)", ylabel="Voltage (mV)", xlim=(280, 1020))
ax.set_title(f"{acq.acq_data.pulse_amp:.0f} pA")
ax.legend(loc="upper left")
plt.show()
```

The epoch table has one row. These are some of its columns:

```{code-cell} ipython3
columns = [
    "Baseline (mV)",
    "Rheobase (pA)",
    "Threshold (mV)",
    "HW (ms)",
    "AHP (mV)",
    "Max Freq (Hz)",
    "Delta V (mV) Membrane Resistance",
    "Sag (mV)",
]
tables["Epoch Parameters"][columns].round(2).T
```

### F-I and I-V curves

The epoch table has the parameters of both fits. The points come from `Acq Parameters`:

```{code-cell} ipython3
import numpy as np

steps = tables["Acq Parameters"]
epoch = tables["Epoch Parameters"].iloc[0]
silent = steps[steps["Freq (Hz)"] == 0]

fig, (fi, iv) = plt.subplots(1, 2)

current = np.linspace(0, 400, 200)
rate = epoch["FI Offset"] + epoch["FI Max Value"] / (
    1 + np.exp(-(current - epoch["FI Midpoint"]) / epoch["FI Slope"])
)
fi.plot(steps["Pulse Amp (pA)"], steps["Freq (Hz)"], "o", color="0.6", markersize=4)
fi.plot(current, rate, color="C3")
fi.set(xlabel="Current (pA)", ylabel="Firing rate (Hz)", title="F-I curve")

current = np.array([-100, 0])
voltage = (
    epoch["Delta V (mV) Slope"] * current + epoch["Delta V (mV) Intercept"]
)
iv.plot(silent["Pulse Amp (pA)"], silent["Delta V (mV)"], "o", color="0.6", markersize=4)
iv.plot(current, voltage, color="C3")
iv.set(xlabel="Current (pA)", ylabel="Change in voltage (mV)", title="I-V curve")
plt.show()
```

The I-V points bend upwards above 0 pA. That is why only currents up to 0 pA are fitted by default.

### Time constant and change in voltage

```{code-cell} ipython3
acq = acqs[1]

fig, ax = plt.subplots()
ax.plot(*acq.acquisition(), color="0.6", linewidth=0.8)
ax.plot(*acq.mem_tau_fit_curve(), color="C3", label="Fit of the time constant")
ax.plot(*acq.delta_v(), color="C0", label="Delta V")
ax.set(xlabel="Time (ms)", ylabel="Voltage (mV)", xlim=(250, 1100))
ax.set_title(f"{acq.acq_data.pulse_amp:.0f} pA")
ax.legend(loc="upper center")
plt.show()
```

The table compares the fit to the two estimates that are always calculated:

```{code-cell} ipython3
columns = ["Pulse Amp (pA)", "Mem Tau Min (ms)", "Mem Tau Deltav (ms)", "Mem Tau Fit Tau"]
steps.loc[steps["Pulse Amp (pA)"] < 0, columns].groupby("Pulse Amp (pA)").mean().round(1)
```

## How it works

### Steps without spikes

**Delta V** is the mean voltage in the second half of the step minus the baseline, which is the mean
voltage before the step. `fraction_window` changes the part of the step that is used.

**Voltage sag.** Hyperpolarization opens HCN channels in cells that have them. Their current (I{sub}`h`)
brings the voltage back towards rest during the step. The sag is the lowest voltage in the first half of
the step minus the voltage used for delta V. It is negative or close to zero, and only measured for
negative currents. The lowest point also contains noise, so cells without I{sub}`h`, like this medium
spiny neuron, still have a sag of a few tenths of a mV.

**Membrane time constant.** The time after the start of a negative step until the voltage has made
63 % (1 - 1/e) of its change. `Mem Tau Min` uses the change to the lowest voltage, `Mem Tau Deltav`
uses delta V. Both take the first sample beyond this level, so noise affects them, mostly in small
steps. `fit_mem_tau` adds an exponential fit from the start of the step to its lowest voltage.

**Membrane resistance** is the slope of a line through delta V against current, from steps without
spikes. The default range ends at 0 pA (`iv_end`), because rectification and currents that activate
close to threshold change the slope above it. In this cell the resistance is 96 MΩ up to 0 pA, but
135 MΩ when all steps without spikes are used. Use the same range for all cells that you compare.

### Finding spikes

A spike is a peak during the step that reaches `min_spike_voltage`, is at least 2 mV higher than the
trace around it, and is at least 2 ms away from a higher peak. The rise must be faster than
`velocity_threshold`. Peaks after the step are counted as rebound spikes and not measured.

### Spike threshold

The threshold is where the voltage starts to rise quickly. The default method, `"piecewise"`, works on
the rate of change (dV/dt) before the peak. It fits one line to the slow part, up to 10 % of the largest
dV/dt, and one to the upstroke, from 10 to 90 %. The threshold is where the lines cross. This figure
repeats the method for one spike:

```{code-cell} ipython3
from clampsuite.functions.current_clamp.spike_threshold import piecewise_threshold

acq = acqs[10]
time, voltage = acq.acquisition()
spike = tables["Spike Parameters"].query("`Acq Number` == 10").iloc[0]
start = np.searchsorted(time, spike["Start (ms)"])
peak = np.searchsorted(time, spike["Peak (ms)"])
dvdt = np.gradient(voltage[start:peak])  # mV per sample

largest = dvdt.argmax()
low = np.flatnonzero(dvdt[:largest] <= 0.1 * dvdt.max())[-1]
high = np.flatnonzero(dvdt[: largest + 1] >= 0.9 * dvdt.max())[0]
sample = np.arange(dvdt.size)
slow = np.polyfit(sample[: low + 1], dvdt[: low + 1], 1)
fast = np.polyfit(sample[low : high + 1], dvdt[low : high + 1], 1)
threshold = piecewise_threshold({"dv": dvdt}, 0, dvdt.size)

per_ms = acq.acq_data.s_r_c  # samples per ms
ms = (sample - threshold) / per_ms
near = (ms > -2) & (ms < 1)

fig, (left, right) = plt.subplots(1, 2)
left.plot((time - time[start]) - threshold / per_ms, voltage, color="0.4")
left.plot(0, spike["Threshold (mV)"], "o", color="C3", label="Threshold")
left.set(xlabel="Time from threshold (ms)", ylabel="Voltage (mV)", xlim=(-2, 3))
left.legend()
right.plot(ms[near], dvdt[near] * per_ms, "o-", color="0.4", markersize=3)
right.plot(ms[near], np.polyval(slow, sample[near]) * per_ms, color="C0", label="Slow part")
upstroke = sample[low - 1 : high + 2]
right.plot(ms[upstroke], np.polyval(fast, upstroke) * per_ms, color="C1", label="Upstroke")
right.axvline(0, color="C3", linewidth=0.8)
right.set(xlabel="Time from threshold (ms)", ylabel="dV/dt (mV/ms)", ylim=(-30, None))
right.legend()
plt.show()
```

In our test recordings the thresholds of later spikes varied less with this method than with
`"third_derivative"`. That shows that it is consistent, not that it is more correct: there is no
known true threshold to compare with. Do not mix methods, because they give different values.

The other methods are `"first_derivative"`, `"second_derivative"`, `"third_derivative"`,
`"max_curvature"`, `"method_ii"`, `"method_vii"`, `"allen_institute"` (5 % of the mean largest dV/dt of
all spikes), `"percentage"` (5 % of the largest dV/dt of the spike) and `"legacy"` (used by old versions).

### Spike shape

A spike is measured from its threshold to the threshold of the next spike, or to the end of the step.

- **Half-width (HW)** is the width halfway between threshold and peak. **Full width (FW)** is the width
  at threshold.
- **AHP** is the lowest voltage after the peak. It is a voltage, not a difference to the threshold.
- **Velocities** are the largest and smallest dV/dt.

### Rheobase

The current of the first step with spikes in each cycle, averaged over the cycles. It cannot be more
exact than the distance between two steps, here 50 pA. A [ramp](ramp) does not have this limit.

### Firing rate and adaptation

The firing rate is the number of spikes divided by the length of the step. All adaptation measures
compare inter-spike intervals (ISI) and need at least three spikes:

| Column | Calculation | Meaning |
|---|---|---|
| `Adaptation` | First ISI / second ISI | Below 1 when the cell slows down at the start. |
| `Divisor SFA` | First ISI / last ISI | Below 1 when the cell slows down over the step. |
| `AI SFA` | Mean of (next ISI - ISI) / (next ISI + ISI) | Above 0 when the cell slows down [^druckmann]. |
| `Local SFA` | Local variation of neighboring ISIs | 0 for regular, about 1 for random spikes [^shinomoto]. |
| `Coefficient Of Variation` | SD / mean of the ISIs | 0 for regular, about 1 for random spikes. |

`IEI Fit` is an exponential through the rate of each interval (1 / ISI) against its number. It needs
more than three spikes. Its time constant is a number of intervals, not a time.

The F-I curve is a sigmoid through the firing rates of all steps from 0 pA up. The cell should be close
to its highest rate at the largest current, otherwise the maximum of the fit is a guess.

## Settings

Settings of {class}`~clampsuite.analysis.current_clamp.acq.CurrentClampAcquisitionConfig`:

| Setting | Default | Meaning |
|---|---|---|
| `min_spike_voltage` | 0 | Voltage in mV that a spike must reach. Lower it for small spikes. |
| `threshold_method` | `"piecewise"` | Method for the spike threshold. |
| `velocity_threshold` | 0 | Smallest dV/dt of a spike in mV/ms. |
| `fraction_window` | (0.5, 1.0) | Part of the step used for delta V, as fractions of its length. |
| `fit_mem_tau` | 0 | Number of exponentials (1 or 2) for the membrane time constant, 0 for no fit. |
| `fit_sag_decay` | 0 | Number of exponentials (1 or 2) for the return from the sag, 0 for no fit. |
| `min_spikes` | 1 | Not used. |

Settings of {class}`~clampsuite.analysis.current_clamp.epoch.CurrentClampConfig`:

| Setting | Default | Meaning |
|---|---|---|
| `acquisition_config` | | The settings above. |
| `iv_start` | `None` | Lowest current in pA for the membrane resistance. `None` for no limit. |
| `iv_end` | 0 | Highest current in pA for the membrane resistance. `None` for no limit. |

## Tables

Times are in ms from the start of the recording. Values that cannot be measured are NaN.

### Spike Parameters

One row per spike.

| Column | Meaning |
|---|---|
| `Spike Number` | Number of the spike in the acquisition, from 0. |
| `Epoch`, `Acq Number`, `Cycle`, `Pulse Amp (pA)` | The acquisition and its current. |
| `Start (ms)`, `End (ms)` | Part of the trace used for the spike. |
| `Peak (ms)`, `Peak (mV)` | The peak. |
| `Threshold (ms)`, `Threshold (mV)` | The threshold. |
| `HW (ms)`, `FW (ms)` | Width at half height and at threshold. The `Left`, `Right` and `(mV)` columns are where it was measured. |
| `AHP (ms)`, `AHP (mV)` | Lowest point after the peak. |
| `Max Velocity (mV/ms)`, `Min Velocity (mV/ms)` | Fastest rise and fall, and their times. |
| `Acceleration (mV/ms2)` | Largest second derivative before the peak, and its time. |
| `Prespike Velocity mV/ms` | Mean dV/dt from the start to the threshold. |
| `AUC`, `AUC Left`, `AUC Right` | Area above threshold: all of it, before and after the peak. In mV × samples, see [Limits](#limits). |

### Acq Parameters

One row per acquisition, with the columns of its first spike at the end.

| Column | Meaning |
|---|---|
| `Baseline (mV)` | Mean voltage before the step. |
| `Baseline Stability` | Difference in mV between the mean voltage before and after the step, without sign. |
| `Delta V (mV)` | Change in voltage. With spikes it is the threshold of the first spike minus the baseline, which is rarely useful. |
| `Peak Deflection (mV)` | Lowest voltage in the first half of the step minus the baseline. |
| `Sag (mV)`, `Sag (ms)` | Size and time of the sag. |
| `Steady State Sag Ratio`, `Peak Deflection Sag Ratio` | Sag divided by delta V or by the peak deflection. |
| `Mem Tau Min (ms)`, `Mem Tau Deltav (ms)` | Membrane time constant without a fit. |
| `Mem Tau Fit Tau` | Fitted time constant in ms. Two exponentials have `Mem Tau Fit Tau Slow`, and the fast one is that times `Mem Tau Fit Multiplier`. |
| `Sag Fit Tau` | Time constant in ms of the return from the sag, with `fit_sag_decay`. |
| `Freq (Hz)` | Firing rate during the step. |
| `Rebound Spike`, `Rebound Spike Start (ms)` | Number of spikes after the step and the time of the first. |

The adaptation columns are explained [above](#firing-rate-and-adaptation).

### Epoch Parameters

One row. Not all columns are averaged over the same acquisitions:

| Column | Averaged over |
|---|---|
| `Rheobase (pA)` and all spike columns | The first spike of the first step with spikes in each cycle. |
| `Sag (mV)`, `Sag (ms)`, both sag ratios, `Peak Deflection (mV)`, `Delta V (mV)` | The steps with the most negative current. |
| `FI Max Value`, `FI Midpoint`, `FI Slope`, `FI Offset` | Fit of all steps from 0 pA up. Rates are in Hz. The slope is in pA: a small one is a steep curve. |
| `Delta V (mV) Membrane Resistance`, `Delta V (mV) Slope`, `Delta V (mV) Intercept` | Fit of the steps without spikes between `iv_start` and `iv_end`, in MΩ, mV/pA and mV. |
| `Max Freq (Hz)`, `Max Amp (pA)` | The highest firing rate of each cycle and its current. |
| Everything else | All currents that have a value, for example `Mem Tau` over all negative steps. |

To get the time constant of one current, average the rows of `Acq Parameters` yourself, as in the
example.

## Limits

- The currents of a cycle must increase. The rheobase uses the first acquisition with spikes, which is
  not the smallest current when the order is mixed.
- `AUC` depends on the sampling rate. Divide it by the number of samples per ms to get mV × ms.
- Some ScanImage recordings of 0 pA contain no pulse. They have no baseline, and the membrane
  resistance of their epoch is NaN. Leave them out with
  {meth}`ExpManager.reject <clampsuite.manager.exp_manager.ExpManager.reject>`.
- Spikes cannot be added or moved by hand. Change the settings and analyze again.

[^druckmann]: Druckmann S et al. (2007). A novel multiple objective optimization framework for
    constraining conductance-based neuron models by experimental data. Frontiers in Neuroscience 1:
    7-18.

[^shinomoto]: Shinomoto S, Shima K, Tanji J (2003). Differences in spiking patterns among cortical
    neurons. Neural Computation 15: 2823-2842.
