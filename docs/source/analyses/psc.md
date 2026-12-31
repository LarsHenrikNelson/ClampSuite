---
file_format: mystnb
kernelspec:
  name: python3
---

# Spontaneous and miniature PSCs

The `psc` analysis finds spontaneous or miniature postsynaptic currents in voltage-clamp recordings. For
each event it gives the amplitude, the rise and the decay, and for each recording the frequency.

## Example

The recordings are mEPSCs of a medium spiny neuron. They are filtered first, because noise makes events
hard to find. Mean subtraction is not needed: the results do not depend on the holding current.

```{code-cell} ipython3
:tags: [remove-output]

from clampsuite import ExpManager, sample_data
from clampsuite.analysis.postsynaptic.acq import PostSynapticAcquisitionConfig
from clampsuite.analysis.postsynaptic.epoch import PostSynapticConfig
from clampsuite.preprocess.filter import FIRFilter

exp = ExpManager()
exp.load_acqs(sample_data("msn_mepsc"))
exp.add_preprocessor(FIRFilter(order=301, low_pass=600, low_width=300))

settings = PostSynapticAcquisitionConfig(
    amp_threshold=5, decay_rise=True, curve_fit_decay=1
)
exp.add_analyses([PostSynapticConfig(acquisition_config=settings)])
exp.analyze()
```

Look at the events before you use the numbers:

```{code-cell} ipython3
import matplotlib.pyplot as plt

epoch = exp.analysis["psc"][4]
acq = epoch.accepted_acquisitions()[61]

fig, ax = plt.subplots()
ax.plot(*acq.acquisition(), color="0.6", linewidth=0.8)
ax.plot(*acq.baselines(), "o", color="C0", markersize=4, label="Baseline")
ax.plot(*acq.peaks(), "o", color="C3", markersize=4, label="Peak")
ax.set(xlabel="Time (ms)", ylabel="Current (pA)", xlim=(2000, 4000))
ax.legend()
plt.show()
```

The epoch table has one row with the averages:

```{code-cell} ipython3
tables = exp.get_all_data()["psc"][4]
columns = [
    "Amplitude (pA)",
    "Rise Time (ms)",
    "Est Tau (ms)",
    "Fit Tau",
    "Freq (Hz)",
    "IEI (ms)",
    "Total time (s)",
]
tables["Epoch Parameters"][columns].round(2)
```

`Event Parameters` has every event, for example to plot distributions:

```{code-cell} ipython3
import numpy as np

events = tables["Event Parameters"]
intervals = events.groupby("Acq Number")["Peak (ms)"].diff().dropna()

fig, axes = plt.subplots(1, 2)
axes[0].ecdf(events["Amplitude (pA)"])
axes[0].set(xlabel="Amplitude (pA)", ylabel="Fraction of events")
axes[1].ecdf(intervals)
axes[1].set(xlabel="Interval (ms)", ylabel="Fraction of intervals")
plt.show()
```

To plot the events on top of each other, align them at their peaks:

```{code-cell} ipython3
before, after = 50, 200  # samples, 5 and 20 ms
aligned = []
for acq in epoch.accepted_acquisitions().values():
    current = acq.acquisition()[1]
    peaks = np.round(acq.peaks()[0] * acq.acq_data.s_r_c).astype(int)
    levels = acq.baselines()[1]
    for peak, level in zip(peaks, levels):
        if peak >= before and peak + after <= current.size:
            aligned.append(current[peak - before : peak + after] - level)
aligned = np.array(aligned)
time = np.arange(-before, after) / acq.acq_data.s_r_c

fig, ax = plt.subplots()
ax.plot(time, aligned.T, color="0.8", linewidth=0.3)
ax.plot(time, aligned.mean(axis=0), color="C3", linewidth=2)
ax.set(xlabel="Time from peak (ms)", ylabel="Current (pA)", ylim=(-50, 15))
plt.show()
```

## How it works

### Finding events

Many programs slide a template along the recording and look for places where it fits. This works less
well when the amplitudes and decays of the events vary a lot. ClampSuite uses deconvolution, a method
published by Pernía-Andrade et al. [^pernia]. The recording is seen as a series of short pulses, one per
event, that were all turned into the shape of a PSC. Deconvolution reverses this: it turns each PSC back
into a short pulse, which is easier to find. The next figures repeat the steps for a part of one
recording.

**1. Template.** A PSC with a typical rise and decay is put into an array of zeros that is as long as the
recording. The PSC starts after a short `spacer` (1.5 ms), so events are found just before they start.
The exact shape is not critical, and the sign always follows the direction of the events.

```{code-cell} ipython3
from scipy.fft import fft, ifft

from clampsuite.functions.template_psc import create_template

acq = epoch.accepted_acquisitions()[61]
time, current = acq.acquisition()
fs = acq.acq_data.fs

template = create_template(amplitude=-15, sample_rate=fs)
kernel = np.zeros(current.size)
kernel[: template.size] = template

fig, ax = plt.subplots()
ax.plot(time[:500], kernel[:500])
ax.set(xlabel="Time (ms)", ylabel="Current (pA)")
plt.show()
```

**2. Deconvolution.** The Fourier transform of the recording is divided by that of the template. The
division also amplifies noise at high frequencies.

**3. Filter.** A 300 Hz low-pass filter removes this noise. Now every event is a peak.

**4. Peaks.** Peaks that are higher than `sensitivity` times the noise are possible events. The noise is
the root mean square of the middle 95 % of all points. The original method uses the standard deviation of
all points, but large events increase it, so that small events are missed.

```{code-cell} ipython3
from clampsuite.functions.mspsc import find_events

divided = np.real(ifft(fft(current) / fft(kernel)))
divided -= divided.mean()
lowpass = FIRFilter(order=351, low_pass=300, low_width=100, window="hann")
deconvolved = lowpass(divided, fs)

low, high = np.percentile(deconvolved, [2.5, 97.5])
middle = deconvolved[(deconvolved > low) & (deconvolved < high)]
threshold = middle.mean() + 4 * middle.std()
starts = find_events(deconvolved, mini_spacing=2, sensitivity=4, fs=fs)

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
axes[0].plot(time, current, color="0.4", linewidth=0.8)
axes[0].plot(time[starts], current[starts], "o", color="C3", markersize=4)
axes[0].set(ylabel="Current (pA)", title="Filtered recording and possible events")
axes[1].plot(time, divided, color="0.4", linewidth=0.5)
axes[1].set(title="Deconvolved", ylim=(-0.1, 0.3))
axes[2].plot(time, deconvolved, color="0.4", linewidth=0.8)
axes[2].plot(time[starts], deconvolved[starts], "o", color="C3", markersize=4)
axes[2].axhline(threshold, color="C0", linewidth=0.8, label="4 times the noise")
axes[2].set(xlabel="Time (ms)", title="Deconvolved and filtered", xlim=(2600, 3300))
axes[2].legend(loc="upper right")
plt.show()
```

The figure uses plain division, `method="fft"`. The default, `"weiner"`, is a Wiener deconvolution: it
divides less where the template has little power compared to the noise. Both find the same events in
this recording. `"template_match"` slides the template along the recording instead.

### Measuring events

Each possible event is measured in the filtered recording, in a window of `event_length`:

1. **Peak.** The first clear peak in the window.
2. **Baseline.** From the rise of the event, go back in time to the highest point before it. The baseline
   is where the current starts to drop from there. An event on the decay of an earlier one is therefore
   measured from the level at which it starts.
3. **Amplitude** is the difference between both, and **rise time** the time between them.
4. **Decay.** `Est Tau` is the time from the peak until the event has dropped to 1/e (37 %) of its
   amplitude. No fit is needed. `curve_fit_decay` adds an exponential fit over at most five times this
   time. The fit stops at the next event, except for the first and the last event of a recording.

`baseline_method="slope_walk"` is the method of older versions. Its result depends on the holding
current.

### Rejecting events

Many possible events are noise or are found twice. An event is kept when all of these are true:

- its peak is at least `mini_spacing` after the last event that was kept
- its amplitude is above `amp_threshold`
- its rise time is between `min_rise_time` and `max_rise_time`
- its decay is longer than `min_decay_time`
- with `decay_rise=True`, its decay is longer than its rise

The table shows what the settings do in the recordings of the example. Compare it to what you see in the
traces before you choose:

```{code-cell} ipython3
:tags: [hide-input]

import pandas as pd

from clampsuite.analysis.postsynaptic.acq import PostSynapticAcquisition

choices = {
    "Default": {},
    "sensitivity=3": {"sensitivity": 3},
    "sensitivity=5": {"sensitivity": 5},
    "amp_threshold=5": {"amp_threshold": 5},
    "decay_rise=True": {"decay_rise": True},
}
rows = []
for name, choice in choices.items():
    config = PostSynapticAcquisitionConfig(**choice)
    amplitudes = []
    for data in exp.epochs[4].values():
        acq = PostSynapticAcquisition(acq_data=data)
        acq.analyze(config)
        amplitudes.extend(acq.data()[1]["amplitude_pa"])
    rows.append((name, len(amplitudes), np.median(amplitudes)))
pd.DataFrame(rows, columns=["Settings", "Events", "Median amplitude (pA)"]).round(1)
```

### Choosing settings

- **Filter:** we use a 600 Hz low-pass for mEPSCs, which gave the most consistent results in our
  recordings. Use the same filter for all cells.
- **`decay_rise`:** turn it on for cells with slow events and membrane noise, such as medium spiny and
  pyramidal neurons. Leave it off for cells with very fast events, such as PV interneurons, where it
  rejects real events.
- **`invert`:** `True` for outward currents, for example IPSCs at a depolarized holding potential.
- **Sampling rate:** the template is made for 10 kHz. For other rates, set
  `template_params=TemplateParams(sample_rate=...)`.

## Settings

Settings of {class}`~clampsuite.analysis.postsynaptic.acq.PostSynapticAcquisitionConfig`. All times are in
ms. Pass them to {class}`~clampsuite.analysis.postsynaptic.epoch.PostSynapticConfig` as
`acquisition_config`. Its own setting `curve_fit_decay` is meant for a fit of the average event, which is
not implemented yet.

| Setting | Default | Meaning |
|---|---|---|
| `method` | `"weiner"` | How events are found: `"weiner"`, `"fft"` or `"template_match"`. |
| `sensitivity` | 4 | Smallest height of a deconvolved peak, in multiples of the noise. |
| `template_params` | `TemplateParams()` | The template: `rise_tau` (0.3), `decay_tau` (5), `risepower` (0.5), `length` (30), `spacer` (1.5) and `sample_rate` (10000 Hz). |
| `invert` | `False` | `False` for inward and `True` for outward currents. |
| `amp_threshold` | 4 | Smallest amplitude in pA. |
| `mini_spacing` | 2 | Shortest time between two peaks. |
| `min_rise_time`, `max_rise_time` | 0.3, 4 | Limits of the rise time. |
| `min_decay_time` | 0.5 | Shortest decay (`Est Tau`). |
| `decay_rise` | `False` | Reject events with a decay that is not longer than their rise. |
| `event_length` | 30 | Length of the window for each event. |
| `baseline_method` | `"climb"` | `"climb"` or `"slope_walk"`. |
| `curve_fit_decay` | 0 | Number of exponentials (1 or 2) of the decay fit, 0 for no fit. |

## Tables

### Event Parameters

One row per event.

| Column | Meaning |
|---|---|
| `Acq Number`, `Peak (ms)` | Acquisition and time of the peak. |
| `Amplitude (pA)` | Always positive. |
| `Rise Time (ms)` | Time from baseline to peak. |
| `Rise Rate (pA/ms)` | Amplitude divided by rise time. |
| `Rise Rate (pA/ms) Regress` | Slope of a line through the middle 80 % of the rise time. |
| `Est Tau (ms)` | Time from the peak to 1/e of the amplitude. |
| `Fit Amplitude`, `Fit Tau`, `Fit Offset` | Decay fit with one exponential, in pA, ms and pA. |
| `Fit Amplitude Fast`, `Fit Amplitude Slow`, `Fit Tau Slow`, `Fit Multiplier`, `Fit Offset` | Decay fit with two exponentials. The fast time constant is `Fit Tau Slow` times `Fit Multiplier`. |

### Acq Parameters

One row per acquisition: its length, the frequency, and averages of its events. `IEI (ms)` is the
interval between two events. Each average has a second column, for example
`Amplitude (pA) log`, or `exp(log(IEI (ms)))` for the interval. This is the geometric mean in the same unit,
which large values affect less.

### Epoch Parameters

One row: the averages over all events of all acquisitions, so an acquisition with many events counts more.
`Freq (Hz)` is the mean of the acquisitions. Intervals are only taken within an acquisition. The averages of
`Peak (ms)` and `Fit Offset` have no meaning.

## Limits

- An event that starts before the previous one has reached its peak cannot be separated from it.
- The number of events depends on the sampling rate and on the filter. Use the same for all cells.
- An event close to the end of a recording, within `event_length`, is not found.

[^pernia]: Pernía-Andrade AJ et al. (2012). A Deconvolution-Based Method with High Sensitivity and
    Temporal Resolution for Detection of Spontaneous Synaptic Currents In Vitro and In Vivo. Biophysical
    Journal 103: 1429-1439.
