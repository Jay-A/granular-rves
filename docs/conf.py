import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "Granular RVEs"
author = "Jay M. Appleton"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]

autodoc_typehints = "description"
autodoc_member_order = "bysource"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

master_doc = "index"

html_theme = "pydata_sphinx_theme"
html_title = "Granular RVEs"
