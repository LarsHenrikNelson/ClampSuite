# ClampSuite <img src="https://raw.githubusercontent.com/LarsHenrikNelson/ClampSuite/main/docs/source/images/logo.png" width="100" title="clampsuite" align="right">

ClampSuite (v0.1.1) is a Python package for analyzing slice electrophysiology data. It reads ScanImage (.mat) and Axon (.abf) files, and files saved by older versions of ClampSuite (.json). If you have a file type that is not supported, please send me some files and I can probably add support.

**ClampSuite has no GUI since version 0.1.0.** You use it from Python scripts or notebooks. The GUI is being rebuilt as a separate package, `clampsuitegui`. The last version with the old GUI is 0.0.4 (`pip install clampsuite==0.0.4`). Scripts written for 0.0.4 do not work with 0.1.0 or later, see the [changelog](https://github.com/LarsHenrikNelson/ClampSuite/blob/main/CHANGELOG.md).

## Analyses

| Name | What it measures |
|---|---|
| `current_clamp` | Current steps: spikes, threshold, rheobase, F-I and I-V curves, voltage sag |
| `ramp` | Current ramps: rheobase, firing rate, I-V curve |
| `chirp` | Impedance and resonance |
| `psc` | Spontaneous and miniature postsynaptic currents, found with FFT deconvolution ([Pernía-Andrade et al., 2012](https://pubmed.ncbi.nlm.nih.gov/23062335/)) or template matching |
| `evoked_psc` | Optically or electrically evoked postsynaptic currents: single pulses, paired pulses and trains |
| `spontaneous_spikes` | Spikes in loose-patch recordings |
| `lfp` | Evoked field potentials: fiber volley, field potential and slope |

Recordings can be filtered, detrended and resampled first. PSC events and spontaneous spikes can be corrected by hand.

## Installation

ClampSuite needs Python 3.11 or newer. With [uv](https://docs.astral.sh/uv/getting-started/installation/), in your project:

```
uv add git+https://github.com/LarsHenrikNelson/ClampSuite.git
```

or with pip, in a virtual environment:

```
pip install git+https://github.com/LarsHenrikNelson/ClampSuite.git
```

Add `@dev_ref` to the end of the address for the development version.

## Usage

```python
from pathlib import Path

from clampsuite import ExpManager
from clampsuite.analysis.postsynaptic.epoch import PostSynapticConfig
from clampsuite.preprocess.filter import FIRFilter

exp = ExpManager()
exp.load_acqs(sorted(Path("path/to/recordings").glob("*.mat")))
exp.add_preprocessor(FIRFilter(order=301, low_pass=600, low_width=300))
exp.add_analyses([PostSynapticConfig()])
exp.analyze()

for epoch, tables in exp.get_all_data()["psc"].items():
    print(tables["Epoch Parameters"])
```

The results are pandas tables. [script_example.py](https://github.com/LarsHenrikNelson/ClampSuite/blob/main/script_example.py) also shows how to change settings, plot and save the results, and correct them by hand. The [documentation](https://clampsuite.readthedocs.io) explains the analyses; it is still under construction.

You can download [test files](https://gin.g-node.org/LarsHenrikNelson/ClampSuite) to try ClampSuite before you use it on your own data.

## Development

1. Install uv and clone this repository. The active branch is `dev_ref`.
2. Create the environment with `uv sync`.
3. Run the tests with `uv run pytest -m "not network"`. `uv run pytest -m network` downloads recordings and tests the analyses on them.
4. Build the docs with `uv run --group docs sphinx-build -W --keep-going docs/source docs/build/html` and open `docs/build/html/index.html`. The pages run their code, which downloads the example recordings once.
5. Lint with `uv run ruff check .` and `uv run ruff format --check .`, and type check with `uv run ty check`.

## License

BSD-3-Clause, see [LICENSE](https://github.com/LarsHenrikNelson/ClampSuite/blob/main/LICENSE). Versions up to 0.0.4 are under the GPLv3.
