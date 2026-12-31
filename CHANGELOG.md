# Changelog

## Unreleased

### Deprecated

- `min_spikes` of `CurrentClampAcquisitionConfig` and `curve_fit_decay` of `PostSynapticConfig` never did
  anything. They give a warning now and will be removed in a future release. To fit the decays of PSCs,
  set `curve_fit_decay` in `PostSynapticAcquisitionConfig`.

### Fixed

- The spike areas (`AUC`, `AUC Left`, `AUC Right`) are in mV × ms. They were in mV × samples, so **these
  values change**: at 10 kHz they are 10 times smaller.
- The membrane resistance of current steps is no longer NaN when a recording of the epoch has no baseline,
  such as a ScanImage recording of 0 pA without a pulse.
- The rheobase of current steps is the smallest current with spikes of each cycle. It was the first
  recording with spikes, which is wrong when the currents are not in increasing order.
- Rebound spikes must be 10 mV high at every sampling rate. The limit was 10 mV at 10 kHz, but 50 mV at
  50 kHz.

## 0.1.1

### Added

- `sample_data` downloads example recordings, for example `sample_data("msn_mepsc")`.
- New documentation with examples that run.

### Deprecated

- The setting `k` of `Pchip` is ignored and gives a warning, because PCHIP is always cubic. It will be
  removed in a future release.

### Fixed

- `MedianFilter` works with its default settings. The default `order` is 5 (was 4, which always
  raised an error), and an even `order` gives a clear error.
- `FIRFilter` works with `window="kaiser"` and `window="gaussian"`. `beta_sigma` sets the beta or the
  standard deviation in samples; without it, a beta of 5.65 or `(order - 1) / 5` is used.
- `Pchip` makes a PCHIP interpolation, which does not overshoot. It made the same spline as
  `BSpline`, so **results with `Pchip` change**.
- `Mean` and `Median` (detrending) use the whole trace by default, also below a sampling rate of
  1000 Hz. The last part of the trace was left out there.

## 0.1.0

First release since 0.0.4 (March 2024). ClampSuite is now a Python library: the analyses were
rewritten as classes that you use from scripts, and the GUI was removed. Scripts written for 0.0.4
do not work with this version, and many results change. Do not mix results from both versions.

`script_example.py` shows the new API.

### Breaking changes

- **The GUI is no longer included.** It is being rebuilt as a separate package, `clampsuitegui`. The
  `clampsuite` command and `python -m clampsuite` are gone. The last version with a GUI is 0.0.4.
- **`ExpManager` has a new API.** Load files with `load_acqs`, add filters with `add_preprocessor`
  and analyses with `add_analyses`, then call `analyze` and `get_all_data`. This replaces
  `create_exp`, `analyze_exp`, `run_final_analysis` and the `save_*` and `load_*` methods.
- **Analysis classes replace the acquisition classes** in `clampsuite.acq`, and epoch classes replace
  the final analyses. Each analysis has a config class with its settings. `AnalysisRegistry` lists
  them: `current_clamp`, `ramp`, `chirp`, `psc`, `evoked_psc`, `spontaneous_spikes` and `lfp`.
- **Preprocessors replace the filter arguments.** Filters, detrending and resampling are classes in
  `clampsuite.preprocess` and can be combined.
- **JSON files are read-only.** Files saved by the old GUI can still be opened, including rejected
  acquisitions and hand-picked mini events (`ExpManager.apply_curation`). Events are measured again.
  Results are pandas tables; ClampSuite no longer writes JSON, YAML or Excel files.
- **Excel:** `openpyxl` and `xlsxwriter` are no longer installed. `DataFrame.to_excel` needs one of
  them.
- **Python 3.11 or newer** is required (was 3.9). Python 3.11 to 3.15 are tested.
- **The license is BSD-3-Clause** (was GPLv3). Version 0.0.4 stays under the GPL.
- Removed: `functions/kde.py` and the `KDEpy` dependency.

### Results that change

- **Spike threshold:** the default method is `"piecewise"`, the crossing of two lines fitted to the
  start of the spike in dV/dt. Thresholds are usually more negative than with `"third_derivative"`.
- **PSC baseline:** the default method is `"climb"`, which finds the onset of the event. Rise times
  are shorter and rise rates higher. The result no longer depends on the holding current.
  `baseline_method="slope_walk"` selects the original method.
- **PSC screening:** `min_rise_time` is 0.3 ms (was 0.5 ms) and `decay_rise` is off (was on), so more
  events are kept. Turn `decay_rise` on for cells with slow events and membrane noise.
- **I-V curve of current steps:** the fit uses currents of 0 pA and below (`iv_end=0.0`). `iv_end=None`
  uses all sweeps without spikes. `iv_start` and `iv_end` are now currents in pA, not positions.
- **Current ramps** have their own analysis, `ramp`, and are no longer in the `current_clamp` results.
  Their rheobase is the current at the threshold of the first spike.

### Added

- Axon files (`.abf`), including the pulses on the digital outputs.
- `evoked_psc` analysis: single pulses, paired pulses and trains, overlapping responses, failures,
  latency, charge and decay fits.
- `lfp` analysis: fiber volley, field potential and slope for every pulse.
- `ramp` analysis: rheobase, firing rate, I-V curve and resistance, and the effect of the ramp speed.
- `chirp` analysis: impedance and resonance, for every sweep and for all sweeps of an epoch together.
  The impedance is averaged over neighboring frequencies (`smooth_hz`). Warns when an `.atf` stimulus
  does not match the recording (sampling rate, length, number of sweeps).
- `spontaneous_spikes` analysis for loose-patch recordings.
- Correct results by hand: add, remove and move PSC events (`add_event`, `remove_event`,
  `update_event`), and add and remove spontaneous spikes (`add_spike`, `remove_spike`).
- Leave out acquisitions and bring them back (`ExpManager.reject`, `restore`).
- Analyze one epoch or acquisition again with other settings (`analyze_epoch`, `analyze_acquisition`).
- Follow and stop a long analysis: the callback is called after every acquisition, and after `cancel`
  the analysis stops, keeps the previous results and returns `False`.
- Write stimulus files for Clampex with `clampsuite.output.write_atf`. Zeros are added at both ends,
  because Clampex does not play the first and last 1/64 of a sweep.
- Voltage sag and I-V curve in the current clamp analysis.
- Documentation of the evoked PSC, LFP and ramp analyses.

### For developers

- `AcquisitionData.acquisition` is calculated once and is read-only. Call `clear_cache()` after
  changing `array` in place.
- New epoch classes implement `_build_tables()`; `features()` calls it when something has changed.
- The project uses uv, ruff and ty.
- numpy 2.4 and newer are supported (`numpy<3`). `neo` must be 0.14.6 or newer.

The unreleased version 0.0.5 is part of 0.1.0. Its changes to the GUI moved to `clampsuitegui`.
