"""Sphinx configuration. Build the docs with

uv run --group docs sphinx-build -W --keep-going docs/source docs/build/html

The pages run their code, which downloads the example recordings once.
"""

import os
from pathlib import Path

from clampsuite import __version__

project = "ClampSuite"
author = "Lars Henrik Nelson"
copyright = "2022, Lars Henrik Nelson"
release = __version__

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
]
# Still describe the old GUI or removed functions. C15b and C15d rewrite them.
exclude_patterns = ["_build", "analysis_methods"]

# -- Pages with code ---------------------------------------------------------

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3
# "cache" would keep old results when only clampsuite changed.
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_in_temp = True
nb_execution_timeout = 300
# The kernels inherit this: size and resolution of the plots.
os.environ["MATPLOTLIBRC"] = str(Path(__file__).parent / "matplotlibrc")

# -- API ---------------------------------------------------------------------

autodoc_default_options = {"members": True}
autodoc_member_order = "bysource"
autodoc_typehints_format = "short"
autodoc_preserve_defaults = True
python_use_unqualified_type_names = True
python_maximum_signature_line_length = 80
napoleon_use_ivar = True
toc_object_entries_show_parents = "hide"


def _settings_as_parameters(app, what, name, obj, options, lines):
    """List the attributes of a class as "Parameters" instead of "Variables"."""
    if what == "class":
        lines[:] = [
            line.replace(":ivar ", ":param ", 1).replace(":vartype ", ":type ", 1)
            for line in lines
        ]


def setup(app):
    # After napoleon, which has the default priority of 500.
    app.connect("autodoc-process-docstring", _settings_as_parameters, priority=600)


intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "handbook": ("https://larshenriknelson.github.io/PatchClampHandbook", None),
}
intersphinx_timeout = 30

# -- HTML --------------------------------------------------------------------

html_theme = "shibuya"
html_title = "ClampSuite"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "images/logo.png"
html_show_sourcelink = False
html_theme_options = {
    "accent_color": "red",
    "light_logo": "_static/logo.png",
    "dark_logo": "_static/logo.png",
    "github_url": "https://github.com/LarsHenrikNelson/ClampSuite",
    "show_ai_links": False,
    "nav_links": [
        {"title": "Get started", "url": "get_started"},
        {"title": "Analyses", "url": "analyses/index"},
        {"title": "API", "url": "api/index"},
        {
            "title": "Patch Clamp Handbook",
            "url": "https://larshenriknelson.github.io/PatchClampHandbook/",
        },
    ],
}
html_context = {
    "source_type": "github",
    "source_user": "LarsHenrikNelson",
    "source_repo": "ClampSuite",
    "source_version": "main",
    "source_docs_path": "/docs/source/",
}
