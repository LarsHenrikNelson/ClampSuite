Loaders
=======

:meth:`ExpManager.load_acqs <clampsuite.manager.exp_manager.ExpManager.load_acqs>` chooses the loader
from the file type. Use a loader directly to get the recordings without an ``ExpManager``.

.. autoclass:: clampsuite.loader.ScanImageLoader
   :members: load_files

.. autoclass:: clampsuite.loader.ABFLoader
   :members: load_files

.. autoclass:: clampsuite.loader.JSONLoader
   :members: load_files, deleted_acqs, read_json

.. autoclass:: clampsuite.loader.json_loader.LegacyCuration

Recordings
----------

.. autoclass:: clampsuite.loader.AcquisitionData

.. autoclass:: clampsuite.loader.PulseSegment

.. autoclass:: clampsuite.loader.acquisition_data.DigitalPulse
