---
file_format: mystnb
kernelspec:
  name: python3
---

# Get started

This page analyzes miniature EPSCs of a medium spiny neuron. The other analyses work the same way,
with their own config.

## Install

ClampSuite needs Python 3.11 or newer. The examples also need matplotlib for the plots.

::::{tab-set}

:::{tab-item} uv
```bash
uv add git+https://github.com/LarsHenrikNelson/ClampSuite.git matplotlib
```
:::

:::{tab-item} pip
```bash
pip install git+https://github.com/LarsHenrikNelson/ClampSuite.git matplotlib
```
:::
::::

## Load

An {class}`~clampsuite.manager.exp_manager.ExpManager` holds the recordings and runs the analyses.
{func}`~clampsuite.datasets.sample_data` downloads example recordings and returns their paths.

```{code-cell} ipython3
:tags: [remove-output]

from clampsuite import ExpManager, sample_data

exp = ExpManager()
exp.load_acqs(sample_data("msn_mepsc"))
```

For your own recordings, pass a list of paths:

```python
from pathlib import Path

exp.load_acqs(sorted(Path("path/to/recordings").glob("*.abf")))
```

ScanImage (`.mat`), Axon (`.abf`) and old ClampSuite (`.json`) files work, but only one type at a
time.

Every sweep is an acquisition with a number. Acquisitions are grouped by epoch. ScanImage files
contain the epoch. All `.abf` files that are loaded together are one epoch.

```{code-cell} ipython3
{epoch: list(acqs) for epoch, acqs in exp.epochs.items()}
```

## Filter

Preprocessors filter, detrend or resample every loaded acquisition. They run in the order in which
they are added. The raw data is kept.

```{code-cell} ipython3
from clampsuite.preprocess.filter import FIRFilter

raw = exp.get_acquisition(61).acquisition
exp.add_preprocessor(FIRFilter(order=301, low_pass=600, low_width=300))
filtered = exp.get_acquisition(61).acquisition
```

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

time = np.arange(raw.size) / exp.get_acquisition(61).s_r_c  # samples per ms
part = (time > 3000) & (time < 3200)

fig, ax = plt.subplots()
ax.plot(time[part], raw[part], color="0.7", linewidth=0.8, label="Raw")
ax.plot(time[part], filtered[part], linewidth=1, label="Filtered")
ax.set(xlabel="Time (ms)", ylabel="Current (pA)")
ax.legend()
plt.show()
```

Load all files before you add preprocessors: they are not applied to files that are loaded later.
All preprocessors are listed in the [API](api/preprocess).

## Analyze

Every analysis has a config with its settings. All settings have a default, except the stimulus of
the chirp analysis. A config cannot be changed afterwards, so make a new one for other settings.

```{code-cell} ipython3
:tags: [remove-output]

from clampsuite.analysis.postsynaptic.acq import PostSynapticAcquisitionConfig
from clampsuite.analysis.postsynaptic.epoch import PostSynapticConfig

settings = PostSynapticAcquisitionConfig(amp_threshold=5)
exp.add_analyses([PostSynapticConfig(acquisition_config=settings)])
exp.analyze()
```

`add_analyses` takes a list, because several analyses can run on the same recordings.

## Tables

`get_all_data` returns the results by analysis, epoch and table name. All tables are pandas
dataframes.

```{code-cell} ipython3
tables = exp.get_all_data()["psc"][4]
list(tables)
```

```{code-cell} ipython3
tables["Acq Parameters"].round(2)
```

## Plot

`exp.analysis` has the analyzed acquisitions. They return what you need for a plot as x and y.

```{code-cell} ipython3
acq = exp.analysis["psc"][4].accepted_acquisitions()[61]

fig, ax = plt.subplots()
ax.plot(*acq.acquisition(), color="0.6", linewidth=0.6)
ax.plot(*acq.peaks(), "o", markersize=4, label="Peaks")
ax.set(xlabel="Time (ms)", ylabel="Current (pA)", title="Acquisition 61")
ax.legend()
plt.show()
```

Leave out a bad acquisition with `exp.reject(61)` and bring it back with `exp.restore(61)`. Then call
`get_all_data` again.

## Save

Save the tables with pandas, for example as CSV files:

```{code-cell} ipython3
from pathlib import Path

folder = Path("results")
folder.mkdir(exist_ok=True)
for name, table in tables.items():
    table.to_csv(folder / f"{name}.csv", index=False)

sorted(path.name for path in folder.iterdir())
```

For Excel files use `table.to_excel`, which needs the package `openpyxl`.

## Next

- The [analyses](analyses/index) with examples, settings and tables.
- {class}`~clampsuite.manager.exp_manager.ExpManager`, for example to analyze a single epoch or
  acquisition again with other settings.
