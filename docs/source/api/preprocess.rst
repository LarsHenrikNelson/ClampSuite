Preprocessors
=============

Filters, detrending and resampling. Add them with
:meth:`~clampsuite.manager.exp_manager.ExpManager.add_preprocessor`; they run in the order in which they
are added.

Filters
-------

In ``clampsuite.preprocess.filter``.

.. autoclass:: clampsuite.preprocess.filter.FIRFilter
   :no-members:

.. autoclass:: clampsuite.preprocess.filter.RemezFilter
   :no-members:

.. autoclass:: clampsuite.preprocess.filter.IIRFilter
   :no-members:

.. autoclass:: clampsuite.preprocess.filter.SavgolFilter
   :no-members:

.. autoclass:: clampsuite.preprocess.filter.EWMAFilter
   :no-members:

.. autoclass:: clampsuite.preprocess.filter.MedianFilter
   :no-members:

.. autoclass:: clampsuite.preprocess.filter.WienerFilter
   :no-members:

.. autoclass:: clampsuite.preprocess.filter.NoFilter
   :no-members:

Detrending
----------

In ``clampsuite.preprocess.detrend``.

.. autoclass:: clampsuite.preprocess.detrend.Mean
   :no-members:

.. autoclass:: clampsuite.preprocess.detrend.Median
   :no-members:

.. autoclass:: clampsuite.preprocess.detrend.Polynomial
   :no-members:

.. autoclass:: clampsuite.preprocess.detrend.LSQSpline
   :no-members:

.. autoclass:: clampsuite.preprocess.detrend.ExpDecay
   :no-members:

Resampling
----------

In ``clampsuite.preprocess.resample``.

.. autoclass:: clampsuite.preprocess.resample.BSpline
   :no-members:

.. autoclass:: clampsuite.preprocess.resample.Pchip
   :no-members:

.. autoclass:: clampsuite.preprocess.resample.Polyphase
   :no-members:

.. autoclass:: clampsuite.preprocess.resample.Decimate
   :no-members:

Your own preprocessor
---------------------

.. autoclass:: clampsuite.preprocess.base.Preprocessor
   :special-members: __call__
