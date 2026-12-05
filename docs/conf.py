"""Sphinx configuration of the PHISE documentation."""

from datetime import datetime

import phise

project = "PHISE"
author = "Vincent Foriel"
copyright = f"{datetime.now().year}, {author}"
release = phise.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
]

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "specs",  # internal requirements and plan, written in French, not part of the user documentation
]

html_theme = "breeze"
html_static_path = ["_static"]
html_logo = "_static/phise_logo.png"
html_title = "PHISE"
html_context = {
    "github_user": "VForiel",
    "github_repo": "PHISE",
    "github_version": "main",
    "doc_path": "docs",
}
html_theme_options = {
    "emojis_header_nav": True,
}

# API reference: types are shown in signatures, parameters are described by the NumPy or Google sections.
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "linkify",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]
myst_fence_as_directive = ["autoclass", "automodule", "autofunction", "autodata", "autoexception", "autosummary"]
