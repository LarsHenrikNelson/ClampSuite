Installation
----------------
ClampSuite needs Python 3.11 or newer.

With `uv <https://docs.astral.sh/uv/>`_, in your project::

    uv add git+https://github.com/LarsHenrikNelson/ClampSuite.git

With pip, in a virtual environment or conda environment::

    pip install git+https://github.com/LarsHenrikNelson/ClampSuite.git

Add ``@dev_ref`` to the end of the address for the development version.

Version 0.1.0 is a Python library without a GUI. The last version with the GUI is 0.0.4
(``pip install clampsuite==0.0.4``).

Optional packages
~~~~~~~~~~~~~~~~~~
-  `matplotlib <https://matplotlib.org/>`_ for plots: ``pip install matplotlib``
-  `openpyxl <https://openpyxl.readthedocs.io/en/stable/>`_ or
   `xlsxwriter <https://github.com/jmcnamara/XlsxWriter>`_ to save tables as Excel files with pandas
