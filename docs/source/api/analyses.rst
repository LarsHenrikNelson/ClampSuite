Analyses
========

Every analysis has four classes:

- The **config** has the settings of the epoch and, in ``acquisition_config``, the **acquisition
  config** with the settings for each acquisition. Pass a config to
  :meth:`~clampsuite.manager.exp_manager.ExpManager.add_analyses`.
- The **epoch** class makes the tables. ``ExpManager.analysis`` has one for every analysis and epoch.
- The **acquisition** class has the results of one acquisition and returns the data for plots. Get
  them with ``accepted_acquisitions()`` of the epoch.

Evoked PSCs
-----------

Name of the analysis: ``evoked_psc``

.. autoclass:: clampsuite.analysis.evoked.epoch.EvokedPSCConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.evoked.acq.EvokedPSCAcquisitionConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.evoked.epoch.EvokedPSCEpoch
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.evoked.acq.EvokedPSCAcquisition
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

Spontaneous and miniature PSCs
------------------------------

Name of the analysis: ``psc``

.. autoclass:: clampsuite.analysis.postsynaptic.epoch.PostSynapticConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.postsynaptic.acq.PostSynapticAcquisitionConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.postsynaptic.epoch.PostSynapticEpoch
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.postsynaptic.acq.PostSynapticAcquisition
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

Current steps
-------------

Name of the analysis: ``current_clamp``

.. autoclass:: clampsuite.analysis.current_clamp.epoch.CurrentClampConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.current_clamp.acq.CurrentClampAcquisitionConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.current_clamp.epoch.CurrentClampEpoch
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.current_clamp.acq.CurrentClampAcquisition
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config
   :inherited-members:

Current ramps
-------------

Name of the analysis: ``ramp``

.. autoclass:: clampsuite.analysis.ramp.epoch.RampConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.ramp.acq.RampAcquisitionConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.ramp.epoch.RampEpoch
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.ramp.acq.RampAcquisition
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config
   :inherited-members:

Chirp
-----

Name of the analysis: ``chirp``

.. autoclass:: clampsuite.analysis.chirp.epoch.ChirpConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.chirp.acq.ChirpAcquisitionConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.chirp.epoch.ChirpEpoch
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.chirp.acq.ChirpAcquisition
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

Evoked LFPs
-----------

Name of the analysis: ``lfp``

.. autoclass:: clampsuite.analysis.lfp.epoch.LFPConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.lfp.acq.LFPAcquisitionConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.lfp.epoch.LFPEpoch
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.lfp.acq.LFPAcquisition
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

Spontaneous spikes
------------------

Name of the analysis: ``spontaneous_spikes``

.. autoclass:: clampsuite.analysis.spontaneous_spikes.epoch.SpontaneousSpikeConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.spontaneous_spikes.acq.SpontaneousSpikeAcquisitionConfig
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.spontaneous_spikes.epoch.SpontaneousSpikeEpoch
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

.. autoclass:: clampsuite.analysis.spontaneous_spikes.acq.SpontaneousSpikeAcquisition
   :exclude-members: analysis_key, load_acquisitions, config, acq_data, acquisition_config

Shared by all analyses
----------------------

.. autoclass:: clampsuite.analysis.base.BaseEpochAnalysis
   :exclude-members: analysis_key, load_acquisitions, config

.. autoclass:: clampsuite.analysis.base.BaseAcquisitionAnalysis
   :members: acquisition, edited, data
   :exclude-members: analysis_key

.. autoclass:: clampsuite.analysis.registry.AnalysisRegistry
