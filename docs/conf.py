"""Sphinx configuration for the JEHLS documentation.

The whole project is imported from the repository root: there is no build
backend and no installed package, so ``sys.path`` points at the checkout.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# JAX must be configured *before* autodoc imports any module. src.constants
# builds jnp arrays at import time, so setting x64 late would document the
# constants with the wrong dtype; the platform pin avoids initializing CUDA on
# a documentation runner.
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ["JAX_ENABLE_X64"] = "True"

project = "JEHLS"
author = "Jacopo Bilotto, Joaquin Garcia-Suarez"
copyright = "2026, EPFL (Ecole Polytechnique Fédérale de Lausanne)"
version = "0.1.0"
release = version

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "sphinxarg.ext",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
language = "en"

autodoc_member_order = "bysource"
autodoc_default_options = {"show-inheritance": True}
autodoc_typehints = "signature"

# Google-style sections ("Args:", "Returns:", "Attributes:") are rendered by
# napoleon; plain prose docstrings still render as the summary paragraph.
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True
napoleon_use_rtype = False

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "tasklist"]
myst_heading_anchors = 3

html_theme = "furo"
html_title = "JEHLS"
html_static_path = ["_static"]
html_logo = "_static/logo.png"
html_favicon = "_static/favicon.png"
html_theme_options = {"sidebar_hide_name": False}
