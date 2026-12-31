# %% [markdown]
# How to analyze recordings with ClampSuite. The example detects mEPSCs; the other
# analyses work the same way with their own config (see the end). The plots need
# matplotlib: `pip install "clampsuite[plotting]"`.

# %%
from pathlib import Path

import matplotlib.pyplot as plt

from clampsuite import AnalysisRegistry, ExpManager
from clampsuite.analysis.postsynaptic.acq import (
    PostSynapticAcquisition,
    PostSynapticAcquisitionConfig,
)
from clampsuite.analysis.postsynaptic.epoch import PostSynapticConfig
from clampsuite.preprocess.filter import FIRFilter

# %% [markdown]
# Load the files. ScanImage (.mat), Axon (.abf) and old ClampSuite (.json) files work,
# but only one type at a time. Acquisitions are grouped by epoch.

# %%
folder = Path("path/to/recordings")
exp = ExpManager()
exp.load_acqs(sorted(folder.glob("*.mat")))
print({epoch: list(acqs) for epoch, acqs in exp.epochs.items()})

# %% [markdown]
# Filter every acquisition. The raw data is kept. Preprocessors run in the order they
# are added, and only on the acquisitions that are loaded.

# %%
exp.add_preprocessor(FIRFilter(order=301, low_pass=600, low_width=300))

# %% [markdown]
# Choose the settings and run the analysis. Every setting has a default. Settings
# cannot be changed afterwards: make a new config instead.

# %%
config = PostSynapticConfig(
    acquisition_config=PostSynapticAcquisitionConfig(amp_threshold=5)
)
exp.add_analyses([config])
exp.analyze()

# %% [markdown]
# The results are pandas tables, for every analysis and epoch.

# %%
tables = exp.get_all_data()["psc"]
for epoch, epoch_tables in tables.items():
    for name, table in epoch_tables.items():
        print(epoch, name, table.shape)
        table.to_csv(f"psc_epoch_{epoch}_{name}.csv", index=False)

# %% [markdown]
# Plot one acquisition with its events. `accepted_acquisitions` has the analyzed
# acquisitions of an epoch by their number.

# %%
epoch, analysis = next(iter(exp.analysis["psc"].items()))
number, acq = next(iter(analysis.accepted_acquisitions().items()))
assert isinstance(acq, PostSynapticAcquisition)

fig, ax = plt.subplots()
ax.plot(*acq.acquisition(), color="0.6", linewidth=0.5)
ax.plot(*acq.peaks(), "o", markersize=3)
ax.set(xlabel="Time (ms)", ylabel="Current (pA)", title=f"Acquisition {number}")
plt.show()

# %% [markdown]
# Correct the results by hand: remove an event, or leave out a whole acquisition.
# Analyzing again discards edited events. `add_event` and `update_event` add and move
# events. Get the tables again after a change.

# %%
event_ids = acq.event_ids()
if event_ids:
    acq.remove_event(event_ids[0])
exp.reject(int(number))  # exp.restore(int(number)) brings it back
tables = exp.get_all_data()["psc"]

# %% [markdown]
# The other analyses. Import the config of an analysis from its `epoch` module, e.g.
# `from clampsuite.analysis.evoked.epoch import EvokedPSCConfig`, and add it with
# `add_analyses`. Several can run on the same files.

# %%
print(AnalysisRegistry.list_available()["epochs"])
