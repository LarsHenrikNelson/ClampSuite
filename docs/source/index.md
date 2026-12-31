---
html_theme.sidebar_secondary.remove: true
---

# ClampSuite

ClampSuite is a Python package for analyzing slice electrophysiology data. It reads ScanImage
(`.mat`) and Axon (`.abf`) files, and files saved by older versions of ClampSuite (`.json`). You use
it from scripts and notebooks. The results are pandas tables.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Get started
:link: get_started
:link-type: doc

Install ClampSuite, then load, filter, analyze, plot and save recordings.
:::

:::{grid-item-card} Analyses
:link: analyses/index
:link-type: doc

An example for each analysis, how it works, its settings and its tables.
:::

:::{grid-item-card} API
:link: api/index
:link-type: doc

All classes and functions you need in a script.
:::
::::

## Available analyses

| Name | What it measures |
|---|---|
| `current_clamp` | Current steps: spikes, threshold, rheobase, F-I and I-V curves, voltage sag |
| `ramp` | Current ramps: rheobase, firing rate, I-V curve |
| `chirp` | Impedance and resonance |
| `psc` | Spontaneous and miniature postsynaptic currents |
| `evoked_psc` | Optically or electrically evoked postsynaptic currents |
| `spontaneous_spikes` | Spikes in loose-patch recordings |
| `lfp` | Evoked field potentials: fiber volley, field potential and slope |

All code in these pages runs as it is: the example recordings are downloaded by
{func}`~clampsuite.datasets.sample_data`.

For patch clamp recording in general, see the
[Patch Clamp Handbook](https://larshenriknelson.github.io/PatchClampHandbook/).

```{toctree}
:hidden:

get_started
analyses/index
api/index
```
