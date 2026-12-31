.. ClampSuite documentation master file, created by
   sphinx-quickstart on Sat Oct 15 11:58:55 2022.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

:html_theme.sidebar_secondary.remove:

ClampSuite: a python package for analyzing slice electrophysiology data.
========================================================================

**ClampSuite** is a Python package to analyze slice electrophysiology data: current clamp, current
ramps, chirps, spontaneous and evoked postsynaptic currents, spontaneous spikes and evoked LFPs. It
reads ScanImage (.mat), Axon (.abf) and old ClampSuite (.json) files.

Version 0.1.0 is used from Python scripts and notebooks. The GUI is being rebuilt as a separate
package, ``clampsuitegui``; the last version with the old GUI is 0.0.4.


.. toctree::
   :hidden:
   :maxdepth: 1

   getting_started/index
   modules/index
   analysis_methods/index
   script_usage/index

.. grid:: 2

   .. grid-item-card::

      Getting started
      ^^^^^^^^^^^^^^^^

      Start here for the installation.

      +++

      .. button-ref:: getting_started_ref
            :expand:
            :color: success
            :click-parent:

            To the getting started guides

   .. grid-item-card::

      Modules
      ^^^^^^^^^

      How to use the evoked PSC and LFP analyses, and the old GUI

      +++

      .. button-ref:: modules_ref
            :expand:
            :color: success
            :click-parent:

            To the module guides
   
   .. grid-item-card::

      Analysis methods
      ^^^^^^^^^^^^^^^^^^^

      In-depth explanation of the analysis methods used by ClampSuite

      +++

      .. button-ref:: analysis_methods_ref
            :expand:
            :color: success
            :click-parent:

            To the analysis methods guides
   
   .. grid-item-card::

      Script usage
      ^^^^^^^^^^^^^^^^^^^

      In-depth explanation of how to use ClampSuite in scripts.

      +++

      .. button-ref:: script_usage_ref
            :expand:
            :color: success
            :click-parent:

            To the analysis methods guides




