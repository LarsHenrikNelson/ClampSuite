# ClampSuite — Development Plan & Status Tracker

**v0.1.0 modernization** · created 2026-11-30 from a full repository audit

> **READ THIS FILE FIRST IN EVERY SESSION.** It is the single source of truth for
> what is being done, why, in what order, and what is off-limits. Work exactly
> ONE chunk per session. Update this file when the chunk is done.
>
> Owner: Lars Henrik Nelson · Active branch: `dev_ref` · Target release: `v0.1.0`

## 1. Boot-up context (read before touching code)

| Item | Value |
|---|---|
| Package | `clampsuite` (repo: ClampSuite) |
| Version | `0.1.0` in `clampsuite/__init__.py` (PyPI latest is **0.0.4** — 0.1.0 never published, no collision; README/CHANGELOG still stale — CHUNK-10; versioning decision 2026-12-01) |
| Architecture | 3 tiers: `functions/` (pure computation) → class tier (`loader/`, `preprocess/`, `analysis/`, `manager/`, `output/`) → `gui/` (PySide6) |
| Registries | `AnalysisRegistry` (`clampsuite/analysis/registry.py`), `PreprocessorRegistry` (`clampsuite/preprocess/base.py`) — dataclass-config driven, keys like `"current_clamp"`, `"chirp"` |
| Loaders | `ScanImageLoader` (.mat), `JSONLoader` (.json), `ABFLoader` (.abf via neo) |
| Data container | `AcquisitionData` + `PulseSegment` (`clampsuite/loader/acquisition_data.py`) |
| Toolchain | **uv only** (`uv run ...`); `pyproject.toml` is the single source of truth |
| Python | `>=3.10` (dev env 3.14.1); numpy pinned `<2.4` |
| Test data | Committed ABF fixtures in `tests/data/abf/` (offline); ScanImage corpora from GIN (marker `network`) |
| Branches | `dev_ref` = ACTIVE dev. `develop` (+95 vs main, 190 behind dev_ref) and `dev_alt` are STALE — removed in CHUNK-10 |

**Recorded baseline (2026-11-30, pre-CHUNK-0):** `pytest -m "not network"` →
**6 collection errors · 1 failure · 11 passed**. Suite is broken until CHUNK-1.

## 2. Ground rules (do not violate)

1. **One chunk per session.** Only the first non-✅ chunk on the board (respect its deps).
2. A chunk is DONE only when every command in its **Done when** section passes.
3. Never edit, test, lint, or type-check the **frozen zones** (below) unless a chunk says so.
4. No `pip install`, no conda, no new dep files. Everything through `uv` / `pyproject.toml`.
5. Docs (Sphinx) are OUT OF SCOPE except where a chunk explicitly says otherwise.
6. When done: set status ✅ with date, append a Session-log entry, commit on `dev_ref`
   (`refactor/CHUNK-N: ...`, `test/CHUNK-N: ...`, `chore/CHUNK-N: ...`).

### Frozen zones
| Zone | Path | Why |
|---|---|---|
| GUI (untested by decree) | `clampsuite/gui/**`, `clampsuite/__main__.py`, `clampsuite/resources.py` | Forms generate from new config classes but analysis-runner is mid-migration; do NOT test/refactor |
| Legacy per-acq classes | `clampsuite/acq/**` | Only kept for GUI compatibility |
| Legacy final analysis | `clampsuite/final_analysis/**` | GUI-era, depends on old `acq` API |

## 3. Decision log (do not re-litigate)

| Date | Decision | Rationale |
|---|---|---|
| 2026-11-30 | GUI is never tested in this effort | GUI frozen; forms OK, analysis runner broken mid-migration |
| 2026-11-30 | uv-only toolchain ("uv-verse") | All packaging/lint/testing/type-check via uv + pyproject |
| 2026-11-30 | Sphinx docs overhaul deferred | Docs very outdated; ignored for now |
| 2026-11-30 | PySide6 stays a hard dependency | Keeps `python -m clampsuite` launching; extras split optional later |
| 2026-11-30 | Delivery in byte-sized chunks | One chunk = one Cline session = one commit |
| 2026-12-01 | Type checker is `ty` (Astral), not mypy | Owner preference; C6 rewritten for ty. mypy mentions in the C0/C3 specs and session log are historical records, not targets |
| 2026-12-01 | GUI extraction to a separate `clampsuitegui` package BEFORE v0.1.0 | PyPI tops out at 0.0.4 and dev_ref was never merged/released, so the first modernized release can be GUI-free; import graph verified one-directional (GUI→core only; nothing in tested core imports `gui`/`acq`/`final_analysis` — only `__main__.py`, which moves too). Removes all three frozen zones + PySide6/pyqtgraph from core. Supersedes the 2026-11-30 "PySide6 stays a hard dependency" row |
| 2026-12-01 | Versioning = plain SemVer; dev_ref releases as `0.1.0` | `0.1.0` was never published, so no collision; 0.0.4 → 0.1.0 correctly signals the breaking overhaul (ExpManager API, filters→Preprocessors, acq→analysis, GUI moved out). The orphaned 0.0.5 CHANGELOG section folds into 0.1.0; `__init__.py` stays the single version source (BUG-10 resolves to that number). Post-release: breaking changes bump MINOR; never reuse/release numbers twice |
| 2026-12-01 | `functions/current_clamp/spike_threshold.py::find_all_spk_thresholds` is dead code — removed, not fixed | Owner decision during C8a. Zero callers (the analysis tier drives thresholds through the `Spike` class); the batch helper was broken for its default method (`fs` never passed), for `legacy` and for `allen_institute`. Removing it deletes those defects instead of papering over them |
| 2026-12-01 | C8a's canary-pinned findings are fixed in-session (owner request), not deferred | The six defects found while writing the C8a tests (`dynamic_baseline_start` double slice, `legacy` NaN leftover, `threshold_value` kwarg swallow, membrane-τ window-relative return, velocity dtype dead branch, `method_ii` inverted mask) are behavior bugs in live code with clear intent from docstrings/call sites — fixed immediately, with the canary tests replaced by fixed-behavior pins |
| 2026-12-01 | `PostsynapticEvent.est_tau` measures the decay tau from the peak (old-package `final_tau_x` semantics) | Owner request: the `decay_rise` screening criterion "worked in the old package" and is wanted for screening bad events. The b9733e2 rename regressed the anchor from `event_peak_x` to `baseline_index` (`est_tau = rise + decay`), so `decay_rise` could never fire and `min_decay_time` was inflated by the rise. `curve_fit_decay`'s 5τ window anchor moved to the peak accordingly; `est_tau_ms` columns now report the decay tau (~5.3 ms on the standard fixture, was ~7.1) |
| 2026-12-01 | `functions/mspsc/create_events.py::create_events` and `functions/current_clamp/spike_velocity.py::find_all_spk_velocities` are dead code — removed (owner decision) | Owner: intended to use them in the classes but decided not to. `create_events` was repaired in C8b (BUG-15) with zero callers; removal keeps `EventCriteria`/`check_event` (used by `analysis/postsynaptic/acq.py` via the module namespace) and the dedup/screening pipeline stays in acq.py (C8g). `find_all_spk_velocities` had been restored in C8b after `9eed07a` accidentally deleted it (BUG-21); the accidental deletion broke imports, the deliberate removal does not (`VELOCITY_KEYS`/`spk_velocity` stay for `Spike`/`SPIKE_PARAMS`) |


## 4. Command reference

| Purpose | Command |
|---|---|
| Fast offline test gate | `uv run pytest -m "not network" --cov=clampsuite --cov-report=term-missing` |
| Real-data tests (GIN download) | `uv run pytest -m network` |
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Type check | `uv run ty check` (frozen zones excluded via `[tool.ty]`; config added in C6) |
| Sync env | `uv sync --group dev` |

## 5. Chunk status board

Legend: ☐ pending · 🔄 in progress · ✅ done · ⏸ deferred-but-planned

| ID | Chunk | Depends on | Status |
|---|---|---|---|
| C0 | uv toolchain consolidation | — | ✅ 2026-12-01 |
| C1 | Clear dead tests → green baseline | C0 | ✅ 2026-12-01 |
| C2 | Analysis wiring + registry safety net | C1 | ✅ 2026-12-01 |
| C3 | Preprocess fixes + tests | C1 | ✅ 2026-12-01 |
| C4 | ExpManager fixes + test rewrite | C2 | ✅ 2026-12-01 |
| C5 | Ruff bring-up | C1 | ✅ 2026-12-01 |
| C6 | ty bring-up | C5 | ✅ 2026-12-01 |
| C7 | CI revamp (uv on Actions) | C5, C6 | ✅ 2026-12-01 |
| C8a | Tests: functions/current_clamp | C3 | ✅ 2026-12-01 |
| C8b | Tests: functions/mspsc + template | C3 | ✅ 2026-12-01 |
| C8c | Tests: functions/curve_fit | C3 | ☐ |
| C8d | Tests: functions lfp/evoked_psc/general/kde/utilities | C3 | ☐ |
| C8e | Tests: analysis/current_clamp | C2–C4 | ☐ |
| C8f | Tests: analysis/chirp | C2–C4 | ☐ |
| C8g | Tests: analysis/postsynaptic | C2–C4 | ☐ |
| C8h | Tests: analysis/spontaneous_spikes | C2–C4 | ☐ |
| C8i | Tests: json_loader round-trip; scanimage audit | C4 | ☐ |
| C8j | Tests: output/write_to_atf | — | ☐ |
| C9 | Port GIN network tests to new classes | C8e–h | ⏸ optional |
| C9a | GUI extraction → `clampsuitegui` | C6 | ☐ |
| C10 | Release hygiene, branches, tag v0.1.0 | C0–C8, C9a | ☐ |

## 6. Chunk specifications

### C0 — uv toolchain consolidation
**Goal:** pyproject.toml = only env definition; everything runs through uv.
- Move dev deps into `[dependency-groups] dev` (ruff, pytest, pytest-cov, mypy); drop `[project.optional-dependencies].testing` and unconfigured `tox`.
- Delete stale specs: `requirements.txt`, `requirements_dev.txt`, `env.yml`, `dev_env.yml`.
- Add `[tool.coverage]`: source `clampsuite`, omit `gui/**`, `acq/**`, `final_analysis/**`, `resources.py`.
- Check lock resolves on 3.14 with numpy `<2.4` (if not: add `numpy>=2.3.1; python_version>="3.14"` marker).
**Done when:** `uv lock` ok; `uv sync --group dev` ok; `uv run python -c "import clampsuite"` ok; offline suite matches recorded baseline.

### C1 — Clear dead tests → green baseline
**Goal:** offline suite collects and passes so later chunks have a gate.
- Delete (target deleted symbols): `tests/current_clamp_acq_test.py`, `tests/mini_acq_test.py`, `tests/oepsc_acq_test.py`, `tests/lfp_acq_test.py`, `tests/filter_acq_test.py`, `tests/functions/filter_functions_test.py` (superseded in C3).
- Rewrite `tests/exp_manager_test.py` minimally for current API (full rewrite in C4). Remove `ExpManager.windows` and old `create_exp`/`load_acq` tests.
**Done when:** `uv run pytest -m "not network"` → 0 errors, 0 failures.

### C2 — Analysis wiring + registry safety net
**Goal:** registry is coherent and import-side-effect guaranteed.
- `clampsuite/analysis/__init__.py`: also import `evoked` and `lfp` (BUG-03).
- Renames: `CurrentClampEpoch`→`ChirpEpoch` (`analysis/chirp/epoch.py`), `EvokedPSCEpoch`→`LFPEpoch` (`analysis/lfp/epoch.py`), `AcquisitionAnalysis`→`EvokedPSCAcquisition` (`analysis/evoked/acq.py`) / `LFPAcquisition` (`analysis/lfp/acq.py`); fix copied current-clamp docstrings.
- Add `tests/analysis/test_registry.py`: `import clampsuite` registers all analyses; every epoch key resolves acq/acq-config/epoch-config; unknown keys raise ValueError.
**Done when:** new test passes; offline suite green.

### C3 — Preprocess fixes + tests
**Goal:** replacement layer for old `filtering_functions` is correct + covered.
- Fix (BUG-07/08): `EWMAFilter.__call__` (missing), `SavgolFilter` honoring mode/deriv/delta, verify FIRFilter zero-phase branch, `AcquisitionData.get_baseline()` (`np.full(baseline, data)` + unbound local).
- Add `tests/preprocess/`: filter (IIR bessel/butter ±zero, FIR, Remez, Savgol, Wiener, Median, NoFilter + `check_*_filter_input` matrix — reuse conftest iir fixtures), detrend, resample (incl. `fs_multiplier`→`AcquisitionData.fs`), registry behavior.
**Done when:** offline suite green; `uv run mypy clampsuite/preprocess clampsuite/loader` clean for those packages.

### C4 — ExpManager correctness + full test rewrite
**Goal:** orchestration tier works end-to-end.
- Fix BUG-05/06: `analyze()`/`get_all_data()` contract (string keys vs config instances; call `analyzer.analyze()`), `add_prepocessor`→`add_preprocessor`, `prepocessing_params`→`preprocessing_params`.
- Rewrite `tests/exp_manager_test.py`: loader auto-detect by suffix (.mat/.json/.abf/unsupported → ValueError), `load_acqs` with ABF fixtures, preprocessor apply, analyze→get_all_data end-to-end (step + ramp sweeps, current_clamp and chirp configs).
**Done when:** offline suite green.

### C5 — Ruff bring-up
**Goal:** lint gate that can fail.
- pyproject: `target-version="py310"`, select `I`, `UP`; replace blanket `F401` ignore with `per-file-ignores` for `**/__init__.py`; `extend-exclude` the frozen zones.
- `uv run ruff check . --fix` then `uv run ruff format .`; review diff (autofix falls back to omit).
**Done when:** `uv run ruff check .` and `uv run ruff format --check .` exit 0 outside frozen zones.

### C6 — ty bring-up
**Goal:** typed core packages using Astral's `ty` (per 2026-12-01 decision — replaces the original mypy plan).
- Swap the checker in `pyproject.toml`: remove `mypy` from `[dependency-groups] dev` and delete the `[tool.mypy]` section; add `ty` to dev deps and a `[tool.ty.src]` exclude for the frozen zones (`clampsuite/gui/**`, `clampsuite/acq/**`, `clampsuite/final_analysis/**`, `clampsuite/resources.py`). `uv sync --group dev` after.
- Loop: `uv run ty check` → fix diagnostics in non-frozen code → repeat until clean. No fixes inside frozen zones; if a frozen-zone file must stay importable but noisy, silence with narrowly scoped ignores rather than editing logic.
- Note: C3's mypy gate already cleaned `preprocess`/`loader`; expect those to pass quickly under ty, the rest is new surface.
**Done when:** `uv run ty check` exits 0.

### C7 — CI revamp
**Goal:** CI tests the branch you actually work on, with real gates.
- Replace `.github/workflows/develop.yml` + `main.yml`: trigger PR/push to `dev_ref`, `astral-sh/setup-uv`, NO `--exit-zero`. Jobs: lint, typecheck, offline tests (matrix 3.10–3.14, ubuntu + one windows leg) with coverage; network GIN job optional/scheduled with existing cache.
**Done when:** PR to `dev_ref` runs all jobs green.

### C8a–C8j — Coverage build-out (one module per session)
Each: synthetic-signal tests; keep arrays deterministic; run coverage before/after; raise `--cov-fail-under` as chunks land. Targets: `functions/**` ≥85%; `analysis/**`, `loader/**`, `preprocess/**` ≥70% (floors enforced from C8e onward). Analysis chunks re-create the coverage the deleted C1 tests provided, against the NEW classes.

- **C8a** `functions/current_clamp/**` — threshold methods incl. `allen_institute`, velocity, width, AHP, adaptation, membrane τ, spike_setting, AUC, voltage_funcs.
- **C8b** `functions/mspsc/**` + `functions/template_psc.py` — deconvolve, event finding/baseline/peak, template.
- **C8c** `functions/curve_fit/**` — each model: known-parameter synthetic recovery within tolerance.
- **C8d** `functions/lfp`, `functions/evoked_psc.py`, `functions/general.py`, `functions/kde.py`, `functions/utilities.py`.
- **C8e** `analysis/current_clamp` acq+epoch — synthetic + ABF fixtures; analyze→features→data contract.
- **C8f** `analysis/chirp` — regressions for impedance-key/FFT-length/truncation fixes.
- **C8g** `analysis/postsynaptic` — incl. outward-current detection regression for mscpc fix.
- **C8h** `analysis/spontaneous_spikes`.
- **C8i** `loader/json_loader` save→load round-trip + `loader/scanimage_loader` audit (network).
- **C8j** `output/write_to_atf.py` round-trip via `tmp_path`.

### C9 — Port GIN network tests to new classes (optional)
- Port the old GIN-corpus tests (msn_current_clamp, msn_mepsc, msn_olfp, msn_oepsc, paired_pulse) to the new analysis classes under the existing `network` marker; run as the scheduled CI job from C7.
**Done when:** `uv run pytest -m network` green for ported tests (network access required).

### C9a — GUI extraction → `clampsuitegui`
**Goal:** core v0.1.0 ships GUI-free; all three frozen zones leave the repo (per 2026-12-01 decision).
- Create the new repo/package `clampsuitegui` (fresh history; README notes it was extracted from ClampSuite): moves `clampsuite/gui/**` → `clampsuitegui/gui/**`, plus `clampsuite/acq/**`, `clampsuite/final_analysis/**`, `clampsuite/__main__.py`, `clampsuite/resources.py`, `icons/`, `resources.qrc` (re-generate `resources.py` there). Own entry point `clampsuitegui = clampsuitegui.__main__:main`; deps `clampsuite>=0.1.0,<0.2`, PySide6, pyqtgraph (+ core deps arrive transitively); version starts at `0.1.0` in lockstep with core. Its own minimal CI: ruff + an import smoke test with `QT_QPA_PLATFORM=offscreen`.
- Core `pyproject.toml`: drop `PySide6` + `pyqtgraph` from `dependencies`; delete `[project.gui-scripts]`; `uv lock`.
- Core config cleanup: remove `clampsuite/gui/**`, `clampsuite/__main__.py`, `clampsuite/resources.py`, `clampsuite/acq/**`, `clampsuite/final_analysis/**` from `[tool.ruff] extend-exclude`, `[tool.ty.src] exclude`, and `[tool.coverage.run] omit` (keep the `script_example` exclusions until C10 rewrites them).
- Delete the moved files from this repo. Verify `uv run python -c "import clampsuite"`, the full offline suite, ruff, and ty are still green — the gates now cover MORE code (former frozen zones are gone, not excluded), so a red gate means real fallout, which must be fixed.
- The C0–C8j test suite is untouched: no chunk ever imported the frozen zones.
**Done when:** offline suite green; `uv run ruff check .`, `uv run ruff format --check .`, `uv run ty check` exit 0; `uv run python -c "import clampsuite"` ok; the `clampsuitegui` package imports with `QT_QPA_PLATFORM=offscreen` in its own venv.

### C10 — Release hygiene
- Author `CHANGELOG.md` 0.1.0 incl. **Breaking changes** (ExpManager API, filters→Preprocessors, acq classes→analysis classes, GUI → separate `clampsuitegui` package; `python -m clampsuite` gone); fold the never-released 0.0.5 section into 0.1.0. Sync version strings to `0.1.0` everywhere (BUG-10 resolution) — this is the first release after published 0.0.4 (2024-03).
- Sync version strings: fix `docs/source/conf.py` double `release` assignment; minimal README refresh (version, uv quickstart, branch; remove the `python -m clampsuite` install/run line — the GUI lives in `clampsuitegui` after C9a); rewrite `script_example.py` to the Registry API.
- Branches: retire `develop` + `dev_alt`; merge `dev_ref`→`main`; tag `v0.1.0`.
- Packaging sanity: `uv build`; install the wheel in a fresh venv; run the offline suite against it.
**Done when:** green CI on `main` with tag `v0.1.0`.

## 7. Bug & findings ledger (2026-11-30 audit — cite IDs, don't re-audit)

| ID | Location | Finding | Fixed by |
|---|---|---|---|
| BUG-01 | 6 test modules in `tests/` | Import deleted symbols (`clampsuite.acq.CurrentClampAcq` etc.; `functions.filtering_functions` gone) → collection errors | C1 |
| BUG-02 | `tests/exp_manager_test.py::test_exp_manager_data` | Asserts old API `ExpManager.windows` → AttributeError | C1/C4 |
| BUG-03 | `clampsuite/analysis/__init__.py` | `evoked`/`lfp` not imported → never registered; `get_epoch("lfp")` raises after plain `import clampsuite` | C2 |
| BUG-04 | `analysis/chirp/epoch.py`, `analysis/lfp/epoch.py`, `analysis/evoked/acq.py`, `analysis/lfp/acq.py` | Copy-paste names: `CurrentClampEpoch` at key "chirp"; `EvokedPSCEpoch` at key "lfp"; two `AcquisitionAnalysis` classes | C2 |
| BUG-05 | `clampsuite/manager/exp_manager.py` | `analyze()` passes config object to `get_epoch()` (wants str key), never calls `analyzer.analyze()`, `cfg.analysis_key` misfires; `get_all_data()` calls `.features()` on dict-of-epochs | C4 |
| BUG-06 | `clampsuite/manager/exp_manager.py` | Typos: `add_prepocessor`, `self.prepocessing_params` | C4 |
| BUG-07 | `clampsuite/preprocess/filter.py` | `EWMAFilter` defines `ewma_filter` but no `__call__`; `SavgolFilter` ignores its `mode`/`deriv`/`delta` fields; `FIRFilter` zero/branch naming needs verification | C3 |
| BUG-08 | `clampsuite/loader/acquisition_data.py::get_baseline` | `np.full(baseline, data)` wrong; `baseline` unbound when no Detrend preprocessor in path | C3 |
| BUG-09 | `.github/workflows/*` | `ruff --exit-zero` (never fails); `ref: develop` pinned to stale branch; dev_ref never tested; no mypy; matrix stops at 3.12 | C7 |
| BUG-10 | version strings | `__init__.py` 0.1.0 vs CHANGELOG 0.0.5 vs README v0.0.4 vs `conf.py` `release` assigned twice (0.0.4→0.0.5) | C10 |
| BUG-11 | dep specs | `requirements.txt` missing `neo`/`KDEpy`; `env.yml` PyQt5-era; `requirements_dev.txt` black/tox unconfigured; 5 overlapping env definitions | C0 |
| BUG-12 | `script_example.py` (root) | Demonstrates old ExpManager API (`create_exp`, `analyze_exp`...) | C10 |
| BUG-13 | branches | `develop` 95 ahead of main but 190 behind dev_ref; `dev_alt` stale | C10 |
| BUG-14 | `analysis/current_clamp/acq.py` | Unused import of `fontTools.misc.bezierTools.curveCurveIntersections`; package only imported by luck via matplotlib's transitive fontTools. Import removed; no dep added | C0 |
| BUG-15 | `functions/mspsc/create_events.py::create_events` | Read a nonexistent `_analysis_variables["event_index"]` key (stale from the MiniEvent rename) → `KeyError` swallowed by a blanket `except Exception` → the function **always returned `[]`**; the dedup/NaN guard used `or` (always true, so it neither deduplicated nor filtered NaN); `event_criteria`/`curve_fit_type` params accepted but never used (no screening, no fitting, despite the docstring). Zero callers — `analysis/postsynaptic/acq.py` inlines a corrected copy and only reuses `EventCriteria`/`check_event` | C8b (repaired, then the function removed per owner decision — see decision log 2026-12-01) |
| BUG-16 | `functions/mspsc/event.py::decay` | `fit_object.params.tau` — `DExpDecayFit` has `tau_slow`, so `decay()` raised `AttributeError` for every `curve_fit_type=2` fit | C8b |
| BUG-17 | `functions/mspsc/event.py::rise_rate_regress` | `np.abs(slope)` applied to the samples branch only (170aa06); the default ms output stayed signed → `rise_rate_pa/ms_regress` negative for inward events in all produced tables | C8b |
| BUG-18 | `functions/mspsc/event_finding.py::deconvolve_array` | `lambd` param dead (docstring still documented it as a live SNR knob); the wiener branch squared the dynamic noise/signal power ratio (1f78b3d carried the `**2` over from the fixed-`lambd` formula → regularization 1/SNR⁴ instead of the standard noise/signal power ratio); invalid `decon_type` → UnboundLocalError; array shorter than the template → cryptic "negative dimensions" ValueError | C8b |
| BUG-19 | `functions/template_psc.py::create_template` | `rise_tau`/`decay_tau`/`length` that round to <1 sample (low sample rates) crashed with `ZeroDivisionError` or built an all-zero kernel (division blowup downstream); now raise clear `ValueError`s. Also `sample_rate: int` annotation → `float` (matches `TemplateParams.sample_rate`; ty flagged the mismatch at every float call site) | C8b |
| BUG-20 | `functions/mspsc/event.py::estimate_decay` | `est_tau_y` was stored in `curve_fit.estimate_decay`'s internally-negated frame for positive-going events (wrong sign in the raw frame for `invert=True`); no consumers repo-wide, fixed for frame correctness | C8b |
| BUG-21 | commit `9eed07a` (C8a follow-up) | Accidentally deleted the **entire** `find_all_spk_velocities` function from `functions/current_clamp/spike_velocity.py` instead of fixing its dtype branch ("pos"→"index") → `current_clamp/__init__.py` + `tests/functions/current_clamp_test.py` imported the missing name → `import clampsuite` failed and the whole offline suite could not collect. Restored from the parent commit with the intended `"index"` dtype switch; suite verified back at 152 passed before C8b work started | C8b (restored, then the function removed per owner decision — see decision log 2026-12-01) |

## 8. Session log (append newest first)

> Format: `### YYYY-MM-DD — CHUNK-X ✅` + bullets (changes, test deltas, surprises, follow-ups). Delete nothing.

### 2026-12-01 — C8b follow-up: restore `decay_rise` screening, remove dead code ✅ (commit pending owner review)
- Owner follow-ups: (a) make the `decay_rise` screening criterion work again ("it worked in the old package"), (b) remove `create_events` and `find_all_spk_velocities` - both intended for the classes but ultimately unused.
- Archaeology: the original `ephysanalysis` `MiniEvent.est_decay` (first commit `64b3a89`) computed `final_tau_x = (est_tau_x - event_peak_x) / s_r_c` - a decay tau anchored at the **peak**. The b9733e2 rename to `est_tau` regressed the anchor to `baseline_index` (`est_tau = rise + decay`), which is why `decay_rise` could never fire and `min_decay_time` comparisons were inflated by the rise. `git log -L` shows the new `est_tau` was baseline-anchored from birth (584e16f) - the regression happened in the rename, not a later edit.
- `functions/mspsc/event.py`: `est_tau()` now subtracts `peak_index` (docstring documents the old-`final_tau_x` semantics); `curve_fit_decay`'s 5tau fit-window anchor moved from `start_index` to `peak_index` (previously overshot by ~4x rise; with peak-anchored `est_tau` it would otherwise undershoot by ~1x rise). `check_event` itself unchanged - `decay_rise` and `min_decay_time` are meaningful again with zero logic edits. Probe: a real 1 ms-decay event (rise 1.4 ms) is now rejected with `decay_rise=True` and accepted with `False`.
- Dead-code removals: `create_events` deleted from `functions/mspsc/create_events.py` (module keeps `EventCriteria`/`check_event`; `analysis/postsynaptic/acq.py`'s namespace usage untouched; the dedup/screening pipeline stays in acq.py for C8g). `find_all_spk_velocities` deleted from `functions/current_clamp/spike_velocity.py` + its `current_clamp/__init__.py` export; `VELOCITY_KEYS`/`spk_velocity` stay (used by `Spike`/`SPIKE_PARAMS`). Both removals are decision-log rows; the BUG-15/BUG-21 ledger rows amended to note repair/restoration followed by deliberate removal.
- Tests: removed the 6 `create_events` tests and the velocity batch test; `test_est_tau_includes_the_rise_time` -> `test_est_tau_measures_decay_from_the_peak` (pins est_tau 5.255 ms = 7.055 - rise 1.8, bridging the old pin); est_tau pins updated (outward/noisy/data variants); the manipulated-indices `decay_rise` test replaced by `test_check_event_decay_rise_rejects_fast_decays` - a REAL fast-decay event (decay_tau=1.0 ms: est_tau 1.227 <= rise 1.4 -> rejected; accepted with `decay_rise=False`) - plus `test_check_event_min_decay_time_uses_the_decay_tau` (min_decay_time=3 accepts, 6 rejects the 5 ms decay; the latter would have PASSED under the baseline-anchored semantics). DExpDecay pin updated for the new window (tau_slow 5.0855; the degenerate split now puts ~1.9 pA in the slow component, so `predict(0)` is asserted as the full model: offset + both amplitudes).
- Surprise: an over-broad section truncation during the test edit also removed the five C8b coverage-extras tests appended after the `create_events` section (`_peak_corr` polarity flip, filterwarnings-decorated `_rms` NaN, flat-window `find_alt_baseline` fallback, nan-est_tau+end_index branch) - caught by the coverage diff (missing lines 23/51/55-57/58/106 reappeared), not by a failure, and all re-added.
- Deltas: **223 -> 217 passed, 20 deselected, 0 errors, 0 failures** (-6 `create_events`, -1 velocity batch, +2 real screening tests); coverage steady: mspsc 92-100 % (`create_events.py` back to 100 % with only `check_event`+`EventCriteria`; `event_baseline` 95 % = the two documented unreachable clamps), `spike_velocity` 100 %, TOTAL 65 %. Gates: `ruff check .` OK, `ruff format --check .` OK (102 files), `ty check` OK.
- Behavior changes owners/users should know: `est_tau_ms` columns in Event/Acq/Epoch Parameters now report the decay tau from the peak (~5.26 ms on the standard fixture, was ~7.06) - matching the old package's displayed "Est tau (ms)" and the GUI label; `min_decay_time=0.5` (the config default) now rejects events with decay tau <= 0.5 ms as originally intended; `curve_fit_decay` fit windows are ~4x rise shorter (fits marginally tighter; tau pins effectively unchanged); `create_events`/`find_all_spk_velocities` are gone from the public surface.
- Follow-ups: C8g - pin the restored est_tau semantics (and the `decay_rise`/`min_decay_time` screening) in the analysis-tier expectations; the acq.py inline loop remains the single home of the dedup/screening pipeline. Commit left to owner (per session agreement).

### 2026-12-01 — C8b ✅ (commit pending owner review)
- **Pre-test probe pass found a broken committed state first**: HEAD (`9eed07a`, the C8a fix commit) had accidentally deleted the whole `find_all_spk_velocities` function from `spike_velocity.py` (message says "remove the dead dtype branch"; the dtype fix never landed) → `import clampsuite` failed and the offline suite could not collect. Restored the function from the parent commit with the intended `"index"` dtype switch (matching the C8a test pins); suite verified back at 152 passed before any C8b work (BUG-21 — owner should double-check how that commit was staged).
- **Probe pass over `functions/mspsc/**` + `template_psc.py` reported to the owner before writing tests** (git archaeology + synthetic-signal probes). Confirmed findings, all fixed in-session per the owner's "fix all" decision (BUG-15..20):
  - `create_events` was dead code: read a nonexistent `"event_index"` key → `KeyError` → blanket `except` → always `[]`; `or`-guard never deduplicated; `event_criteria`/`curve_fit_type` accepted but unused. Rewritten to mirror `analysis/postsynaptic/acq.py`'s inline pipeline exactly (find_peak → dedup on `peak_index` → find_baseline/estimate_decay → `check_event` screening → curve-fit pass limited to the next event's baseline) plus an `invert: bool = False` passthrough so C8g can swap the inline copy for this call. Blanket `except` removed (fail loudly). Probe: 13 decon peaks → 5 events (was 0).
  - `event.decay()` crashed with `AttributeError` on DExpDecay fits (`params.tau` vs `tau_slow`) — now isinstance-switches; `curve_fit/__init__.py` exports `DExpDecayFit`/`SExpDecayFit` for it.
  - `rise_rate_regress` was signed in the ms branch (abs added in 170aa06 to the samples branch only) → default `rise_rate_pa/ms_regress` negative for inward events; now `abs` in both branches, ms == samples·(fs/1000).
  - `deconvolve_array`: removed the dead `lambd` param (bit-identical output for lambd=4 vs 100 in the probe) and fixed the wiener regularization to the standard noise/signal power ratio (`+ lambda_reg`; the `**2` was carried over from the fixed-lambd era by 1f78b3d); added `ValueError` for unknown `decon_type` (was UnboundLocalError) and for arrays shorter than the template (was "negative dimensions"); docstring rewritten to the actual parameters.
  - `create_template`: `ValueError` when rise_tau/decay_tau/length round to <1 sample (was `ZeroDivisionError` / all-zero kernel at low sample rates); `sample_rate: int` → `float` (matches `TemplateParams`; ty flagged every float call site).
  - `PostsynapticEvent.estimate_decay`: `est_tau_y` mirrored back into the raw frame for positive-going events (was stored in the internally-negated frame; no consumers repo-wide but the only remaining polarity inconsistency).
- **New tests** (`tests/functions/template_psc_test.py`, 10; `tests/functions/mspsc_test.py`, 61; all synthetic/deterministic, fs = 10 kHz): template geometry/normalization/sign/sample-rate scaling + the three guards; deconvolution (fft/weiner shape + centering, weiner ≈ fft within 1e-3, wiener-regularization regression pin, detection at onset − spacer exactly incl. the two ~20 % side-lobes, train detection, both guards); `find_events` (height/distance semantics via sharp spikes on a 0.2 pA rms floor, below-sensitivity miss); `template_match` (shape + the derived +142-sample mode="same" alignment); `noise_mad`/`_rms` (trimmed-rms semantics — trimming the middle 95 % of a normal gives rms ≈ 0.87σ — outlier immunity, constant→NaN); `find_peak`/`_peak_corr` (event minimum, −1 without event, positive-going auto-polarity, deeper-earlier-minimum refinement, polarity flip); `find_baseline`/`find_alt_baseline` (pre-event baseline, positive flip, alt-baseline bump selection, flat-window fallback); `PostsynapticEvent` end-to-end (init state, setitem validation, full inward lifecycle pinned to probe values: peak 207, baseline 189, amp 19.7729, rise 1.8 ms, est_tau 7.055 ms ≈ rise+tau, est_tau_y −7.274, SExpDecay τ 5.08 recovery, DExpDecay degenerate fit + working `decay()` (BUG-16 pin), curve-fit end-limiting τ 4.2, both nan-est_tau branches, decay/decay_fit ranges incl. the `endpoint=False` grid, `data()` keys/values in both fit states and the legacy `_ms` key names under `output_type="samples"` (documented, not changed), noisy-event pins, outward/invert and no-invert auto-polarity parity); `check_event` matrix (each criterion, mini-spacing vs previous and the prior_peak=0 first-event rule, start-after-peak, the effectively-inert `decay_rise` branch pinned via manipulated indices with explanation); `create_events` (side-lobe dedup → 1 event, 5-event train with per-event pinned indices/amplitudes/rise/est_tau, amp_threshold screening 5→0, 20 ms end-of-array skip, invert passthrough, empty input).
- **Behavior changes owners/users should know**: wiener deconvolution output is now slightly smoother (regularization ~SNR² larger than before; probe max delta after the post-filter ≈ 7e-5 vs 0.0035 rms — well under detection-threshold effects); `rise_rate_pa/ms_regress` columns flip from negative to positive for inward events; `create_events` now returns real events (it silently returned `[]` before) and actually screens/fits; sub-sample template params and bad decon types raise `ValueError` instead of crashing obscurely; `est_tau` semantics (baseline-anchored, so it includes the rise time) documented and pinned — NOT changed, but flagged: if `min_decay_time` should exclude the rise time, that is a deliberate semantics decision for the owner.
- Deltas: **152 → 223 passed · 20 deselected · 0 errors · 0 failures**; coverage: `create_events` 18→**100 %**, `event` 22→**100 %**, `event_baseline` 11→**95 %** (lines 51/55 are provably unreachable negative-clamp guards: `i < s_r_c` forces a negatively-bounded slice that always empties the `argrelmax` window, so the `< 0` clamps can never fire), `event_finding` 33→**100 %**, `event_peak` 16→**100 %**, `template_psc` 50→**100 %**; TOTAL 58→65 %. Warnings 9→7 (filterwarnings marks for the intentional `_rms` NaN test). Gates: `ruff check .` ✅, `ruff format --check .` ✅ (102 files), `ty check` ✅ (isinstance-narrowed fit objects in tests; two narrow intentional-violation ignores: frozen `TemplateParams` assignment, invalid `decon_type`).
- Surprises: (a) the HEAD import breakage (BUG-21) — caught because `import clampsuite` failed on the very first probe; (b) deconvolution side-lobes are intrinsic (±68 samples, ~20 %, even noiseless + template-matched — they are the post-filter's impulse-response shape) and the pipeline's dedup is what collapses them, now pinned by test; (c) `find_events` operates on positive-going (deconvolved) peaks — a negative-bump probe signal is invisible to it; (d) `_rms` returns NaN when >95 % of samples share one value (empty trimmed middle), so an all-zero-baseline signal defeats detection — real decon traces always carry noise, noted for C8g.
- Follow-ups: C8g — `analysis/postsynaptic/acq.py` can delegate its inline event loop to the repaired `create_events` (semantics now identical, incl. `invert`); C8g — the epoch `get_features` mean over `rise_rate_pa/ms_regress` will shift positive with BUG-17's fix; the `data()` key names hardcoding `_ms` under `output_type="samples"` left as legacy output naming. Commit `test/C8b: ...` left to owner (per session agreement).

### 2026-12-01 — C8a follow-up: fix the flagged findings (owner request) ✅ (commit pending owner review)
- Owner asked to fix the six defects the C8a test pass had pinned as canaries. All fixes are in `functions/current_clamp/**` (non-frozen); every fix keeps the documented/call-site intent:
  - `spike_setting.dynamic_baseline_start`: removed the second slice of the already-sliced gradient (`dv` was `np.gradient(v[start:peak])` but was then re-sliced `dv[start_index:peak_index]`). The ISI search now sees the whole window, so results no longer depend on `start_index` — previously any `start_index > 0` (how `analysis/current_clamp/acq.py` always calls it) hid the early AHP repolarization and returned a window start ~1000 samples too early. The misleading "last 25%" fallback comment corrected to 33%.
  - `spike_threshold.legacy`: removed the `finally: peak = np.nan` debug leftover that discarded the try/except result (the method always returned NaN, and `Spike.analyze("legacy")` crashed in `find_width` on `int(nan)`). Both real branches now work: acceleration-gate crossing and voltage-minimum fallback; a missing dV/dt peak propagates `IndexError` into `Spike.find_threshold`'s `first_derivative` fallback.
  - `spike_threshold.derivative_threshold`: parameter renamed `threshold` → `threshold_value` so `Spike.find_threshold`'s `threshold_value=...` kwarg reaches it instead of being silently swallowed by `**kwargs`. The analysis tier's `allen_institute` path now actually applies the 5%-of-mean-max-velocity criterion it computes (only affects runs that select `threshold_method="allen_institute"`; the default config is `third_derivative`).
  - `membrane_time_constant_min`/`_deltav`: return `tau + pulse_start` (absolute array index) instead of the window-relative offset — the analysis tier stores the value under `mem_tau_*_index` and the output layer converts `*index*` keys to absolute ms, so produced `mem_tau` columns were previously mislabeled by the pulse-start offset. Docstrings added.
  - `spike_velocity.find_all_spk_velocities`: dtype switch now keys on `"index"` (was `"pos"`, which never matched any `*_index` key) so index arrays are integer and the mV/ms arrays float. No callers outside tests.
  - `spike_threshold.method_ii`: the mask was inverted (`mask=dv != 0` masked the *valid* samples and left the 0/0 NaNs unmasked) and `temp.data.argmax()` read that garbage, degenerating to the window start on any trace with flat dV/dt. Now `mask=dv == 0` + masked-aware `temp.argmax()`; on the standard trace the threshold moves from the window start (1000) to 1983 (65% up the rise, −55 mV).
  - `event.Spike.find_threshold`: removed the unreachable duplicate `except IndexError` clause (dead since forever; the first handler already covers the fallback).
- Tests (`tests/functions/current_clamp_test.py`, 39 → 42): the three canaries were replaced with fixed-behavior pins — `test_dynamic_baseline_start_window_offset_invariant` (start_index 0 and 1000 both → 2980/1031), `test_spike_allen_institute_threshold_value_is_honored` (default → 1979, 3.0 → 1980, impossible 6.0 → IndexError fallback → 1979), the four `legacy` tests (acceleration-gate hit → 3, voltage-min fallback → 0, no-peak → IndexError, via-Spike fallback → 1979); membrane expectations moved to absolute `PULSE_START + 151/351`; velocity dtype assertions now integer/float per key; the `method_ii` pin updated to (1983, −55.0) with the finiteness special-case removed (prespike velocity is finite again).
- Deltas: **149 → 152 passed · 20 deselected · 0 errors · 0 failures**; coverage: `event.py` 98→**100%**, `spike_velocity.py` 93→96%, `spike_setting.py` 9 stmts 100%, everything else unchanged (91–100%). Gates: `ruff check .` ✅, `ruff format --check .` ✅ (100 files), `ty check` ✅.
- Behavior changes owners/users should know: `allen_institute` threshold runs and `method_ii` thresholds change for configs that select them; `mem_tau_*_index` values in produced data tables are now true absolute indices (the C4/C8-era synthetic tests don't assert those columns); spike windows for spikes ≥2 start earlier (end of repolarization instead of rise onset) via the `dynamic_baseline_start` fix.
- Follow-ups: none from this pass. Commit `fix/C8a: ...` left to owner (per session agreement).

### 2026-12-01 — C8a ✅ (commit pending owner review)
- **Dead code removal (owner decision):** deleted `find_all_spk_thresholds` from `functions/current_clamp/spike_threshold.py` and its export from `functions/current_clamp/__init__.py`. Probes confirmed zero callers repo-wide (the analysis tier builds spikes via `Spike`); the batch helper was additionally broken for its default method (`third_derivative`/`first_derivative`/`second_derivative` — `fs` never passed → TypeError), for `legacy` (TypeError) and for `allen_institute` (comma-indexed `dv[peaks[index-1], peak]` → IndexError for ≥2 peaks; strict `dv > max(dv)` could never match with 1 peak). Its removal also deleted the unreachable duplicate `except IndexError` and the `percentage` missing-`+start` defect. Decision-log row added.
- **One-line API alignment:** `"piecewise"` added to `ThresholdType` — the function was registered in `ThresholdFunctions` and reachable via `Spike.analyze` but missing from the advertised Literal (ty caught the mismatch from the new tests). No runtime behavior change.
- **New `tests/functions/current_clamp_test.py`** (39 tests, all synthetic/deterministic, fs=10 kHz): `Spike.analyze` end-to-end for all 10 threshold methods with per-method pinned thresholds and cross-method structural invariants (widths bracket the peak, `hw_mv` = threshold↔peak midpoint, `fw_mv` = the method's threshold level, AHP at peak+30/-75 mV, max velocity 50 mV/ms on the 5 mV/sample rise); the `IndexError` → `first_derivative` fallback via a 1.5 mV/sample spike; `prespike_velocity` AttributeError/ValueError branches; `event()` with and without a threshold (2 ms pre-threshold shift); `set_end_index`; acceleration; direct unit tests for the `piecewise` degenerate branches, `derivative_threshold`/`percentage_threshold` offsets and the `legacy` NaN pin; batch `find_all_spk_widths`/`find_all_spk_auc` (auc = auc_left + auc_right partition invariant)/`find_all_spk_velocities`/`find_all_ahps` consistency checks; `dynamic_baseline_start` (repolarization, flat-ISI and monotonic-fallback cases); adaptation/SFA family incl. zero-divisor and short-train NaN paths; membrane τ (1−1/e crossing verified at 151/351 samples for τ=15.05/35.05 ms); `voltage_sag` peak deflection.
- Deltas: **110 passed → 149 passed · 20 deselected · 0 errors · 0 failures**; coverage `functions/current_clamp`: `event.py` 83→98% (only the unreachable second `except IndexError` remains), `spike_threshold.py` 22→97%, `spike_velocity.py` 33→93%, `spike_width.py` 61→97%, `spike_auc.py` 60→91%, `spike_ahp.py` 30→100%, `spike_adaptation.py` 95→100%, `spike_setting.py` 82→100%, `membrane_time_constant.py`/`voltage_funcs.py` stay 100%. Gates: `ruff check .` ✅, `ruff format --check .` ✅ (100 files), `ty check` ✅.
- Findings logged as canary tests (pin current behavior; a fix must update the test):
  - `spike_setting.dynamic_baseline_start` re-slices the already-sliced gradient (`dv = np.gradient(v[start:peak])` then `dv[start_index:peak_index]`), so any `start_index > 0` — which is how `analysis/current_clamp/acq.py` always calls it — drops the first `start_index` ISI samples from the search and returns a window start far too early (1980 instead of ~2980 on the canary trace). Not fixed (tests-only scope); the canary test documents it.
  - `spike_threshold.legacy` always returns NaN (`finally: peak = np.nan` debug leftover discards the try/except result); `Spike.analyze("legacy")` then crashes in `find_width` (`int(nan)`). Direct-call NaN pin added.
  - `Spike.find_threshold` passes `threshold_value=...` but `derivative_threshold`'s parameter is named `threshold`, so the value lands in `**kwargs` and the 5.0 mV/sample default is always used. Canary test added.
  - `membrane_time_constant_min`/`_deltav` return an offset relative to `pulse_start`, not an absolute index, but `acq.py` stores the value under `mem_tau_*_index` and the output layer converts `*index*` keys to absolute ms — production `mem_tau` values are therefore window-relative mislabeled as absolute times. Not fixed (tests-only scope); flagged for the owner.
  - `find_all_spk_velocities` types every key float64 — its `if "pos" in key` dtype switch never matches the `*_index` key names (dead branch). Documented in the test.
  - `method_ii` divides by `dv**3` with a mask on `dv != 0`, but reads `temp.data` for argmax — the unmasked 0/0 leaves NaN at the first flat (dV/dt = 0) sample, which argmax selects, so on flat-baseline traces the method degenerates to the window start (and a NaN prespike velocity). Pinned with explanation.
- Surprises: the editor truncated the test file during creation (two mid-function seams caught by ast.parse/pytest collection and repaired before any assertion ran); `method_ii`'s NaN-argmax behavior differs from the pre-session probe only because that probe's window started at 1100, not 1000.
- Follow-ups: owner to decide on fixing `dynamic_baseline_start` (canary test + analysis expectations in C8e), `legacy`, the `threshold_value` kwarg and the membrane-τ index semantics — none block C8b. Commit `test/C8a: ...` left to owner (per session agreement).

### 2026-12-01 — PLAN amendment: GUI extraction before v0.1.0 + versioning decision (no chunk executed)
- Owner requests: (a) move the GUI out of the package into a separate `clampsuitegui` package, and (b) sort out versioning before the release — both now to happen BEFORE v0.1.0 rather than after (supersedes the previous session's "split after v0.1.0" recommendation).
- Evidence gathered: PyPI publishes only 0.0.1 / 0.0.2 / 0.0.4 (latest 0.0.4, wheel, 2024-03-22, `requires_python>=3.9`); git tags `v0.0.2`/`v0.0.4` on `main` match. The 0.0.5 CHANGELOG section and dev_ref's `__version__ = "0.1.0"` were never released — so `0.1.0` is collision-free on PyPI. Import-graph check re-confirmed the dependency is one-directional (GUI→core only; nothing in the tested core imports `gui`/`acq`/`final_analysis` — only `__main__.py`, which moves too).
- Recorded: two decision-log rows (GUI extraction pre-release, superseding the 2026-11-30 PySide6-hard-dep row; versioning = SemVer, dev_ref = `0.1.0`, 0.0.5 folds into 0.1.0, `__init__.py` is the single version source). New chunk **C9a** (GUI extraction → `clampsuitegui`, dep C6) added to the board between C9 and C10 with a full spec; C10 depends on it and its CHANGELOG bullet now folds in the orphaned 0.0.5 section and lists the GUI move as a breaking change. §1 version row updated with the PyPI facts.
- Sequencing rationale: extraction slots after the C8 testing chunks so the in-flight coverage build-out is not disturbed (C8a–j never touch the frozen zones), but before C10 so v0.1.0 ships clean, GUI-free, with the README/CHANGELOG written exactly once.
- No code touched this session. The first pending non-✅ chunk remains **C8a**. Commit `chore/PLAN: ...` left to owner (per session agreement).

### 2026-12-01 — C7 ✅ (commit pending owner review)
- Replaced `.github/workflows/develop.yml` + `main.yml` with a single `ci.yml` (BUG-09): `--exit-zero` lint gone (lint can now fail), stale `ref: develop` pin gone, pip → uv-only (`astral-sh/setup-uv@v10` + `uv sync --group dev` against the committed `uv.lock`), ty type check added (per the 2026-12-01 decision), Python matrix 3.10–3.14 (was 3.10–3.12), offline suite runs with coverage (`uv run pytest -m "not network" --cov=clampsuite --cov-report=term-missing`). Triggers: push + PR to **`dev_ref`** per the spec, plus **`main`** as a superset so C10's "green CI on main" gate works without another CI edit; also `workflow_dispatch`. `permissions: contents: read`, `concurrency` cancel-in-progress per ref, `fail-fast: false` on the test matrix.
- Test matrix shape: ubuntu × 3.10–3.14 plus one windows leg (`windows-latest` + 3.14) — the "ubuntu + one windows leg" spec; the Windows leg catches path/OS-specific breakage without doubling the matrix.
- Lint job runs `uv run ruff check .` in the **directory-walk form** per the C5 session-log lesson (file-targeted ruff checks bypass `extend-exclude` and would trip over frozen-zone files) + `uv run ruff format --check .`; separate `typecheck` job runs `uv run ty check` (frozen zones excluded via `[tool.ty.src]`).
- New `network.yml` splits the GIN job out of the PR gate ("optional/scheduled"): weekly cron Mondays 06:00 UTC (carried over from old develop.yml) + `workflow_dispatch`; checkout pinned `ref: dev_ref` (same pattern as the old scheduled job's `ref: develop`, now pointed at the active branch); the existing `actions/cache@v4` `~/.clampsuite` GIN cache and its `clampsuite-test-data-*` key (hashed on `tests/data_downloads.py`) kept verbatim; runs `uv run pytest -m network` (the 20 remaining network-marked scanimage-loader tests, to be ported at C9). Note: GitHub runs scheduled workflows from the **default branch's** copy of the file (`main`), so the cron goes live once `main` carries it (C10 merge at the latest); until then it's manual-dispatch only.
- setup-uv v10 note: its auto-cache disable for sensitive events applies to `pull_request_target`/`workflow_run`/`release` only — none of our triggers — but `enable-cache: true` is set explicitly anyway.
- Validation: both YAML files parse (`yaml.safe_load`); every command CI runs was executed locally on this machine and exited 0 — `ruff check .`, `ruff format --check .` (99 files already formatted), `ty check` ("All checks passed!"), offline suite **110 passed · 20 deselected · 0 errors · 0 failures** with the coverage report (TOTAL 53%). The done-when ("PR to dev_ref runs all jobs green") can only be fully confirmed after the owner pushes and opens a PR — Actions cannot be exercised from here.
- Observation: the coverage report shows `clampsuite/__main__.py` at 0% — it's in the frozen table (§2) but C0's `[tool.coverage.run] omit` (and its spec) lists only gui/acq/final_analysis/resources.py. Harmless today (no `--cov-fail-under` yet); suggest adding it to the omit list in the first C8 chunk when floors get enforced.
- Follow-ups: C9 — port/verify the network tests under the scheduled job; C10 — after the merge to main the cron activates and the `dev_ref` pin in network.yml should be re-checked (main == dev_ref content at that point). Commit `ci/C7: ...` left to owner (per session agreement).

### 2026-12-01 — C6 ✅ (commit pending owner review)
- pyproject.toml: `mypy` dropped from `[dependency-groups] dev` (lock shed mypy, mypy-extensions, typing-extensions, pathspec), `[tool.mypy]` deleted, `ty` added (resolved to ty 0.0.115); `uv sync --group dev` ok. Added `[tool.ty.src]` exclude for the frozen zones — including `clampsuite/__main__.py` per the C5 lesson (spec text omits it). Also excluded `script_example.py` + `script_example.ipynb` (~29 of the 75 initial diagnostics): both still demonstrate the pre-registry ExpManager API (BUG-12, C10 rewrites them) and `matplotlib` is only a `plotting` extra, so its import can't resolve in the dev env; both are commented for re-inclusion at C10.
- First full run: 75 diagnostics → fixed/silenced to 0. Categories and dispositions:
  - `tests/exp_manager_test.py`: `seg_type` params typed `Literal["step", "ramp", "other"]` (matches `PulseSegment`/`acq_type`), which let the dead mypy `# type: ignore[arg-type]` be deleted outright.
  - `tests/preprocess/test_detrend.py`: `assert proc.baseline_ is not None` added before the 5 `np.allclose(proc.baseline_, ...)` uses (narrows `ndarray | None`).
  - `tests/preprocess/test_filter.py`: `MedianFilter(order=5.0)` float→int coercion test kept, one narrow `# ty: ignore[invalid-argument-type]` (the coercion is the C3-fixed behavior under test).
  - `tests/loader/acq_data_test.py`: frozen-property violation inside `pytest.raises` silenced with one narrow `# ty: ignore[invalid-assignment]` (the violation is the point of the test).
  - `functions/current_clamp/spike_velocity.py`: honest signature — `find_all_spk_velocities` returns `dict[str, np.ndarray]` (arrays per key), was mis-annotated `dict[str, int | float]`; local `velocity_measures` annotated. No callers exist yet (C8a will add them).
  - `functions/evoked_psc.py`: `Event` TypedDict split — required core (`peak_x`/`peak_y`/`amplitude`) + non-total extras (`baseline`/`start_x`/`rise_time`/`end_x`, only some detectors populate them); `_iterative_peak_window` and `iterative_peak_prominence` return `list[Event]` (was `Event` — which also made `iterative_peak_window` iterate the TypedDict's *keys* as `str` upstream of the `i["peak_x"] /= ...` error). No callers outside the module; evoked analysis classes are C2 stubs.
  - `functions/load_functions.py`: `NumpyEncoder.default` parameter renamed `obj`→`o` to match `JSONEncoder.default` (keyword-compat override; no behavior change). `NumpyDecoder.default`'s fallback `json.JSONDecoder.default(self, obj)` flagged — real latent bug: `JSONDecoder` has no `default` (decoders use `object_hook`), so the line raises AttributeError if ever reached; it's unreachable via `json.load(cls=NumpyDecoder)`. Kept byte-identical with a narrow `# ty: ignore[missing-attribute]` + explanatory comment; revisit at C8i.
  - `loader/json_loader.py`: mypy `# type: ignore[override]` → `# ty: ignore[incompatible-method-override]` (returns raw parameter dicts, not `AcquisitionData` — still a C8i revisit).
  - `loader/neo_loader.py`: ty flow-infers neo's unannotated `self.header = None` into awkward unions (`int | list[int] | ndarray | ...` values), so every `file.header["signal_channels"]`/`["nb_segment"]` subscript was flagged. Fixed with `None` guards (same `ValueError("File header is None")` idiom already used in `process_acquisitions`, plus one for `secondary_channel is None` in `process_secondary_channel`) and `np.asarray(...)` wrappers around the subscripted values (runtime no-op on the real ndarrays; `header`/`channels` locals hoisted in `process_acquisitions`).
  - `analysis/postsynaptic/epoch.py`: `assert isinstance(value, PostSynapticAcquisition)` before `value.events()` (base `_acquisitions` is typed `dict[str | int, BaseAcquisitionAnalysis]`; `events()` exists only on the concrete class).
- Deltas: **`uv run ty check` → "All checks passed!", exit 0** (done-when). Regression gates all green: `ruff check .` exit 0, `ruff format --check .` 99 files already formatted, offline suite **110 passed · 20 deselected · 0 errors · 0 failures** (unchanged). Stale `.mypy_cache/` deleted.
- Surprises: `NumpyDecoder.default` latent AttributeError (above) was the only genuine runtime bug the pass surfaced; everything else was annotation drift. Also: ruff's C5-era `[tool.ruff]` header was accidentally consumed during the first pyproject edit (TOML briefly had orphaned keys + duplicate `[dependency-groups]`) — caught by `uv sync` parse error and fixed before any tooling ran.
- Follow-ups: C8i — resolve the `JSONLoader.load_files` override honestly and decide the fate of `NumpyDecoder.default`; C10 — rewrite `script_example.py`/`.ipynb` to the Registry API and remove them from `[tool.ty.src]` exclude. Commit `refactor/C6: ...` left to owner (per session agreement).

### 2026-12-01 — C5 ✅ (commit pending owner review)
- pyproject.toml ruff config: `[tool.ruff] target-version = "py310"`, `select = ["E4", "E7", "E9", "F", "I", "UP"]`, `per-file-ignores` `**/__init__.py = ["F401"]`, `extend-exclude` = frozen zones. Note: ruff's `select` *replaces* the default rule set, so the defaults are spelled out explicitly — a bare `select = ["I", "UP"]` would have silently disabled `F401` and made the per-file-ignores swap meaningless.
- Frozen-zone excludes: `clampsuite/gui/**`, `clampsuite/acq/**`, `clampsuite/final_analysis/**`, `clampsuite/resources.py` **plus `clampsuite/__main__.py`** (in PLAN §2's frozen table but absent from the C5 spec list). The initial pass missed `__main__.py` and autofix removed its side-effectful `from . import resources` (resource/icon registration); change reverted and the file added to `extend-exclude`.
- 90 autofixes (`ruff check . --fix`): ~57 `F401` unused imports outside `__init__.py` (previously blanket-ignored — this is the bulk of the 92 total), `I001` import sorting in 5 files, `UP007` unions in non-frozen code (none left outside frozen zones after exclusions), `UP015` `open(path, "r")` → `open(path)`, `UP034` extra parens, `UP035` `typing.Callable` → `collections.abc.Callable`. Diff reviewed; all removals verified unused (suite re-run green).
- 2 manual `F841` dead-assignment removals (behavior-preserving): `functions/current_clamp/spike_threshold.py` (`idx_5` computed but only the emptiness guard on `idx_5_matches` matters) and `loader/scanimage_loader.py::find_stim_pulse_data` (`pulse_width` parsed but never in the return tuple — initializer + parse dropped).
- `ruff format .`: 17 files reformatted (analysis stubs, functions, `neo_loader`, `exp_manager`, tests). No `docs/**` files changed (checked first), no frozen-zone files touched (verified via `git diff --name-only`).
- Deltas: gates `uv run ruff check .` → exit 0 ("All checks passed!"); `uv run ruff format --check .` → "99 files already formatted". Offline suite unchanged: **110 passed · 20 deselected · 0 errors · 0 failures**. C3's mypy gate on `preprocess`/`loader` still clean (11 files).
- Surprises: (a) the `__main__.py` frozen-zone miss above; (b) ruff lints files passed explicitly on the CLI even when excluded (`ruff check clampsuite/__main__.py` reports its `F401`) — the gate is the directory-walk form `ruff check .`, which respects `extend-exclude`; C7's CI job must use the directory form.
- Follow-ups: none blocking. Commit `refactor/C5: ...` left to owner (per session agreement).

### 2026-12-01 — PLAN amendment: ty replaces mypy (no chunk executed)
- Owner request: type checking moves from mypy to Astral's `ty`. The uv-only toolchain stands unchanged (C0 already enforced it; decision-log row kept).
- Updated §4 type-check command and the C6 spec to ty; added a decision-log row. mypy mentions inside the C0/C3 specs and older session-log entries were left as-is — they record what was actually run, and the log is append-only.
- `pyproject.toml` deliberately untouched this session: the mypy→ty dependency/config swap is C6's first step (one chunk per session). mypy is still installed; ty is not yet.
- C7's "typecheck" CI job from C6 will therefore run `ty check` on Actions.

### 2026-12-01 — C4 ✅ (commit pending owner review)
- BUG-06 fixed in `manager/exp_manager.py`: `add_prepocessor` → `add_preprocessor`, `self.prepocessing_params` → `self.preprocessing_params`. Verified by repo-wide search that nothing (incl. the frozen GUI) referenced the misspelled names. `add_preprocessor` now also records the added preprocessors in `preprocessing_params` (the attribute was previously dead weight; useful later for JSON round-trip in C8i).
- BUG-05 fixed: `analyze()` now derives the registry key via `cfg.analysis_key()` (before: passed the config *instance* to `get_epoch()` and indexed `self.analysis` with the un-called `cfg.analysis_key` method object), builds one epoch analyzer per epoch from the config, calls `load_acquisitions()` and — newly — `analyzer.analyze()` (per-acquisition analysis never ran before). `get_all_data()` now iterates the `{analysis_key: {epoch_id: analyzer}}` structure, calls `features()` per analyzer and returns `{analysis_key: {epoch_id: df_dict}}` (before: called `.features()` on the inner dict → AttributeError). Contract documented in docstrings and pinned by tests.
- Typing cleanup while touching the file: `analysis_config: list[BaseConfig]`, `analysis: dict[str, dict[int, BaseEpochAnalysis]]`, `loader: BaseLoader | None`, `load_acqs` path normalization rewritten (`paths: list[Path]`, was pre-existing mypy union-attr errors). `uv run mypy clampsuite/manager` → clean (2 files).
- Rewrote `tests/exp_manager_test.py` (7 → 14 tests): default state incl. `preprocessing_params`, `set_callback`, ABF autodetect (Path + str, committed fixture), `.mat`/`.json` autodetect via stubbed `load_files` (no GIN/network needed), loader persistence across calls (first suffix wins), multi-ABF load (both fixtures, structure checks), `add_preprocessor` application (`NoFilter` + `Mean`: preprocessors attached to every loaded acq, `Mean` yields zero-mean processed data, `get_baseline` returns gain-corrected raw mean), `add_preprocessor` before loading records only, `add_analyses` with real config instances, empty `get_all_data()` → `{}`. End-to-end with deterministic synthetic sweeps: two epochs × (subthreshold step, spiking step with 3 spikes @10 kHz, hyperpolarizing step with sag, ramp) → current_clamp asserts `analyze()` string-key contract + per-acquisition run, `Freq (Hz) > 0`, finite `Delta V (mV)`, finite sag on the hyperpolarizing sweep, and `Rheobase (pA)` = 150/250 per epoch; chirp end-to-end with a synthesized 1→500 Hz stimulus matrix (columns keyed by `acq_number`) asserts finite impedance, `q > 0`, `frequency_hz` inside `(f0, f1)`, and the `Acq Parameters`/`Frequency`/`Epoch Parameteres` table keys; multi-config test runs current_clamp + chirp on the same epochs and asserts raw data is not consumed.
- No changes needed in `analysis/**` — the C2 classes satisfied the contract as-is once the manager called them correctly.
- Deltas: `103 passed` → **`110 passed · 20 deselected · 0 errors · 0 failures`**; `exp_manager.py` coverage 100%; TOTAL 35% → 54%.
- Surprise: `ABFLoader.load_files` folds *all* files of one call into a single epoch (`epoch_count` incremented once per call, cycles per file) — multi-file loads land in one epoch keyed by that single id; noted for C8i/user expectations, not changed here.
- Follow-ups: `chirp/epoch.py` still writes the `"Epoch Parameteres"` typo key and stores a `Series` (not DataFrame) there — left for C8f. `script_example.py` (C10) and root `testing.py` (scratch, out of plan) still demonstrate the old API. Commit `fix/C4: ...` left to owner (per session agreement).

### 2026-12-01 — C3 ✅ (commit pending owner review)
- BUG-07 fixed in `preprocess/filter.py`: `EWMAFilter` got its missing `__call__` (delegates to `ewma_filter`); `SavgolFilter.__call__` now passes `deriv`/`delta`/`mode` through to `savgol_filter`; `MedianFilter.__call__` had a *possibly-unbound* `order` (`int` default never assigned — would raise `UnboundLocalError` at runtime), fixed with unconditional `int(self.order)`.
- BUG-07 EWMA regression found via git archaeology: the refactor changed `a = [1, alpha - 1]` to `a = 1`, turning plain `ewma` into a pure gain (verified against legacy `ewma_filt` at 720491f). Restored `a = [1, alpha - 1]`; `ewma_a` was already faithful to legacy.
- BUG-07 FIR zero-phase branch **verified, not changed**: `"fir_zero"` → `signal.filtfilt`, plain `"fir"` → centered single-pass convolution — mapping is byte-identical to the original intent (8692a1c) and consistent with IIR `"*_zero"` → `sosfiltfilt`. Documented with a comment; no behavior change.
- FIR/IIR/Remez `__call__` now raise `ValueError` when both cutoffs are `None` (previously fell through every branch → unbound `filt_array`; also required for mypy).
- BUG-08 fixed in `loader/acquisition_data.py::get_baseline`: unbound `baseline` when no `Detrend` ran (now returns the processed data as its own baseline) and the nonsensical `np.full(baseline, data)` branch removed; `np.arange` loop → `range`; docstring added.
- Extra fixes needed for the gates: `ExpDecay` baseline assignment `baseline_[:peak] = y_fit` was a size-broadcast crash (y_fit has `n - peak` samples); now `baseline_[peak:] = y_fit` (fit covers the post-peak decay, pre-peak baseline stays 0). `Polyphase.__call__` used hardcoded `8, 2` instead of its `up`/`down` fields (defaults preserved behavior).
- mypy tooling: `mypy_path = "clampsuite"` made `clampsuite/types.py` shadow stdlib `types` (mypy could not even start) — removed; added `follow_imports = "silent"` so per-package gates report only the named packages (C6 lists all non-frozen packages explicitly, so nothing stays hidden). Loader typing cleanup: `Sequence[Path | str]` loader signatures (mypy joined `list[Path] | list[str]` iteration to `object`), `dict[str, Any]` annotations, `secondary_channel: int | None`, typed `_epoch_map`s, `PulseSegment` Literal typing, `json_loader.load_files` override annotated with `# type: ignore[override]` (returns raw parameter dicts, not `AcquisitionData` — revisit at C8i).
- Added `tests/preprocess/` (`__init__.py`, `conftest.py` with a `make_acq` factory, `test_filter.py` 40 tests, `test_detrend.py` 12 incl. `get_baseline`, `test_resample.py` 7 incl. `fs_multiplier`→`AcquisitionData.fs`, `test_registry.py` 6): IIR bessel/butter ±zero (pass/stop band tone amplitudes + zero-vs-causal peak alignment), FIR/Remez low/high/bandpass, Savgol smoothing + deriv/delta exactness + mode, Wiener, Median spike removal, NoFilter, EWMA both variants, `check_*_filter_input` matrices, detrend family, resample family, registry keys.
- Deltas: `29 passed` → **`103 passed · 20 deselected · 0 errors · 0 failures`**; `uv run mypy clampsuite/preprocess clampsuite/loader` → clean (11 files). Coverage: preprocess 98–100%, `acquisition_data` 93%, `neo_loader` 88%; `json_loader` (19%) and `scanimage_loader` (13%) remain for C8i.
- Surprises: MedianFilter unbound-`order` and EWMA `a = 1` regressions were not in the ledger; both found while writing the required tests.
- Follow-ups: `Pchip` resampler actually uses `make_interp_spline` (misnomer, not pchip) — flagged for a later chunk, not changed here. Remez stopband ripple with default unit weights is ~0.1–0.25 (tested accordingly); consider exposing weights later. Commit `fix/C3: ...` left to owner (per session agreement).

### 2026-12-01 — C2 ✅ (commit pending owner review)
- BUG-03 fixed: `clampsuite/analysis/__init__.py` now imports `evoked` and `lfp`; both subpackage `__init__.py` files filled with `from . import acq, epoch` (matching chirp/current_clamp/postsynaptic/spontaneous_spikes) so `import clampsuite` registers everything.
- BUG-04 fixed via renames: `chirp/epoch.py` `CurrentClampEpoch`→`ChirpEpoch`; `lfp/epoch.py` `EvokedPSCEpoch`→`LFPEpoch`; `lfp/acq.py` `AcquisitionAnalysis`→`LFPAcquisition`; `evoked/acq.py` `AcquisitionAnalysis`→`EvokedPSCAcquisition` (evoked epoch class name `EvokedPSCEpoch` was already correct and stays). No references outside `analysis/**` existed (verified by repo-wide search; GUI resolves via registry keys only).
- Copied current-clamp docstrings fixed in `chirp/epoch.py` (ChirpConfig docstring also documented `iv_start`/`iv_end`/`rectify` attributes that don't exist on the class — removed), `chirp/acq.py` (ChirpAcquisitionConfig), `postsynaptic/epoch.py` ("postynaptic" typo, "spike detection"→"event detection", "current clamp analysis"→"postsynaptic analysis", "Acquistion" typo).
- Registry coherence: added minimal registered config stubs `EvokedPSCAcquisitionConfig`/`EvokedPSCConfig` and `LFPAcquisitionConfig`/`LFPConfig` (no extra fields; key-scoped `analysis_key()` only) so every epoch key resolves all four registry lookups. The evoked/lfp epoch+acq classes remain abstract stubs (no `analyze`/`features` bodies) — instantiation is later-chunk work (C8e–h territory).
- Added `tests/analysis/__init__.py` + `tests/analysis/test_registry.py`: (a) `import clampsuite` registers exactly the 6 keys (`current_clamp`, `chirp`, `evoked_psc`, `lfp`, `psc`, `spontaneous_spikes`) in acquisitions+epochs; (b) per-key param test that all four getters resolve with matching `analysis_key()`; (c) unknown keys raise `ValueError` on all four getters.
- Deltas: `18 passed` → **`29 passed · 20 deselected · 0 errors · 0 failures`** (`pytest -m "not network"`; coverage run also green, TOTAL 35%).
- Follow-ups: evoked/lfp analyses are still unimplemented stubs (abstract methods) — fine for now, but C8e–h-style tests for them would need real implementations first. Commit `refactor/C2: ...` left to owner (per session agreement).

### 2026-12-01 — C1 ✅ (commit pending owner review)
- Deleted the 6 dead test modules (BUG-01): `tests/current_clamp_acq_test.py`, `tests/mini_acq_test.py`, `tests/oepsc_acq_test.py`, `tests/lfp_acq_test.py`, `tests/filter_acq_test.py`, `tests/functions/filter_functions_test.py` (superseded in C3). Stale `__pycache__` dirs removed too.
- Rewrote `tests/exp_manager_test.py` minimally for the current API (BUG-02 gone): default state, `set_callback`, `load_acqs` auto-detect → `ABFLoader` (Path + str, committed ABF fixture), unsupported suffix → `ValueError`, `add_analyses` extends config, `get_all_data()` on empty manager returns `{}`. Deliberately excludes `analyze()`/`get_all_data()` end-to-end and the `add_prepocessor` typo path — those are broken by BUG-05/06 and get tested in the C4 rewrite.
- Deltas: baseline `1 failed · 11 passed · 6 collection errors · 44 deselected` → **`18 passed · 20 deselected · 0 errors · 0 failures`** (`uv run pytest -m "not network"` and with `--cov` both green). Deselected count dropped 44→20 because the deleted modules held 24 network-marked tests.
- Surprise: none. One self-inflicted path bug caught by the first run (`parents[1]` vs `parents[0]` for the ABF fixture dir since `exp_manager_test.py` sits directly in `tests/`).
- Follow-ups: none blocking. Commit `test/C1: ...` left to owner (per session agreement).

### 2026-12-01 — C0 ✅ (commit pending owner review)
- pyproject.toml: dev deps consolidated in `[dependency-groups] dev` (ruff>=0.14.9, pytest>=6.0, pytest-cov, mypy); dropped `[project.optional-dependencies].testing` and `tox`. `plotting`/`data` extras kept.
- Added `[tool.coverage.run]`: source `clampsuite`, omit `clampsuite/gui/**`, `clampsuite/acq/**`, `clampsuite/final_analysis/**`, `clampsuite/resources.py` (verified: no frozen-zone rows in coverage report).
- Deleted stale specs: `requirements.txt`, `requirements_dev.txt`, `env.yml`, `dev_env.yml` (MANIFEST.in and `.readthedocs.yaml` unaffected; `docs/requirements.txt` untouched — docs out of scope). `dev_env.yml` was untracked (gitignored); `.coverage`/`.coverage.*` added to `.gitignore`.
- `uv lock` resolves on 3.14.1 with numpy `<2.4` (numpy 2.3.5 has cp314 wheels); no marker needed. Lock: 47 packages, tox + transitive deps dropped. `uv sync --group dev` ok; `uv run python -c "import clampsuite"` ok.
- Offline suite (`pytest -m "not network" --continue-on-collection-errors`): **1 failed, 11 passed, 44 deselected, 6 collection errors** — matches recorded baseline exactly. (Plain run interrupts at the 6 collection errors; use the flag to see the full baseline shape.)
- Surprise (→ BUG-14): uv's exact sync removed matplotlib/fontTools and `import clampsuite` then failed on an *unused* `fontTools` import in `analysis/current_clamp/acq.py`; removed the import instead of adding a dep.
- Known consequence: `.github/workflows/{develop,main}.yml` still do `pip install -e ".[testing]"` → stale CI will break until C7 (already planned; those workflows test stale branches only).
- Follow-ups: none blocking. Commit `chore/C0: ...` left to owner (per session agreement).

### 2026-11-30 — PLAN created
- Full audit performed; baselines recorded; chunks C0–C10 agreed; decisions logged.
